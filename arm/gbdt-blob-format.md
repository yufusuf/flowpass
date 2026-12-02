# GBDT blob format

The file that `export_gbdt.py` writes and `gbdt.c` reads, shown on a small
example: two trees, three classes. The deployed model has 300 trees and 120
classes and uses the same structure.

Reference: `models/tree_classifier/export_gbdt.py`, `arm/gbdt.h`, `arm/gbdt.c`.


## 1. Leaf ordinals

A tree has two kinds of nodes:

- **internal nodes** hold a split (feature id + threshold) and no class weights;
- **leaf nodes** hold a class vector and no split.

Both kinds share one node array, numbered `0,1,2,...`. The class vectors are in
a **separate packed table** that has no rows for internal nodes. A leaf
therefore has two numbers:

```
node index:   0      1      2      3      4
              ^      ^      ^      ^      ^
            inner   LEAF   inner  LEAF   LEAF

leaf table:          row0          row1   row2      <- only 3 rows exist
```

The **leaf ordinal** is the second one: the leaf's position among its tree's
leaves, in ascending node order. Node 1 -> ordinal 0, node 3 -> ordinal 1,
node 4 -> ordinal 2. It is a count, not a node index or a byte offset.

The node stores this per-tree count rather than the global table row because
the field has **14 bits**: the top two bits of `flags` are the LEAF and DEFLEFT
flags, so the maximum is 16383. A per-tree ordinal fits. A global row across
the deployed model's 18,715 leaves needs 15 bits.


## 2. Example model

### Tree 0: five nodes, three leaves

```
node0: is x[5] < 100.0 ?   (NaN goes LEFT)
        |                \
      yes                 no
        |                  \
     node1: LEAF        node2: is x[12] < 3.5 ?   (NaN goes RIGHT)
                             |               \
                           yes                no
                             |                 \
                         node3: LEAF        node4: LEAF
```

The leaves get ordinals 0, 1, 2 in ascending node order. Their weight vectors
come from XGBoost's `leaf_weights`, which is already in ascending node order, so
the exporter assigns ordinals by counting:

```
ordinal 0  (node1):  [ 0.5, -0.2,  0.1]
ordinal 1  (node3):  [-0.3,  0.8,  0.0]
ordinal 2  (node4):  [ 0.1,  0.1, -0.6]
```

### Tree 1: three nodes, two leaves

```
node0: is x[2] < 50.0 ?   (NaN goes RIGHT)
       |            \
    node1: LEAF   node2: LEAF
```

```
ordinal 0  (node1):  [ 0.2,  0.2, -0.4]
ordinal 1  (node2):  [-0.1,  0.0,  0.3]
```


## 3. Storage

Four arrays, with the trees concatenated.

### Array A: `nodes[]`, 8 bytes each

`struct gbdt_node { float split; uint16_t left; uint16_t flags; }`

```
                 split      left    flags     meaning
        ---------------------------------------------------------------
tree 0  nodes[0]  100.0f      1     0x4005    inner, feature 5, NaN->left
        nodes[1]    -         -     0x8000    LEAF, ordinal 0
        nodes[2]    3.5f      3     0x000C    inner, feature 12, NaN->right
        nodes[3]    -         -     0x8001    LEAF, ordinal 1
        nodes[4]    -         -     0x8002    LEAF, ordinal 2
        ---------------------------------------------------------------
tree 1  nodes[5]   50.0f      1     0x0002    inner, feature 2, NaN->right
        nodes[6]    -         -     0x8000    LEAF, ordinal 0
        nodes[7]    -         -     0x8001    LEAF, ordinal 1
```

`flags` bits:

```
0x4005  =  0100 0000 0000 0101
           ^                        bit15 = 0  -> internal node
            ^                       bit14 = 1  -> NaN goes left (DEFLEFT)
              ^^^^^^^^^^^^^^        low 14 bits = 5 -> feature id 5

0x8002  =  1000 0000 0000 0010
           ^                        bit15 = 1  -> leaf
            ^                       bit14 unused for leaves
              ^^^^^^^^^^^^^^        low 14 bits = 2 -> leaf ordinal 2
```

Two properties of `left`:

1. **It is local to the tree.** `nodes[5].left == 1` refers to `nodes[5+1]`,
   not `nodes[1]`, because tree 1 starts at global index 5. Each tree numbers
   its nodes from 0.

2. **The right child is not stored.** It is always `left + 1`. The exporter
   renumbers each tree breadth-first, adding the left child and then the right
   (`flatten_tree`). This keeps the child field at 16 bits and puts both
   possible next nodes on one cache line.

### Array B: `node_base[]`, where each tree starts in `nodes[]`

```
node_base = [0, 5, 8]
             ^  ^  ^
             |  |  +-- end (total node count)
             |  +----- tree 1 starts at nodes[5]
             +-------- tree 0 starts at nodes[0]
```

### Array C: `leaves[]`, the weight table

```
global row 0:  [ 0.5, -0.2,  0.1]   <- tree 0, ordinal 0
global row 1:  [-0.3,  0.8,  0.0]   <- tree 0, ordinal 1
global row 2:  [ 0.1,  0.1, -0.6]   <- tree 0, ordinal 2
global row 3:  [ 0.2,  0.2, -0.4]   <- tree 1, ordinal 0
global row 4:  [-0.1,  0.0,  0.3]   <- tree 1, ordinal 1
```

Flat in memory, row-major, no gaps:

```
0.5, -0.2, 0.1, -0.3, 0.8, 0.0, 0.1, 0.1, -0.6, 0.2, 0.2, -0.4, -0.1, 0.0, 0.3
```

Each element is 4 bytes (fp32), 2 (fp16) or 1 (int8), depending on the
encoding.

### Array D: `leaf_base[]`, where each tree's rows start

```
leaf_base = [0, 3, 5]
             ^  ^  ^
             |  |  +-- end (total leaf count)
             |  +----- tree 1's rows start at global row 3
             +-------- tree 0's rows start at global row 0
```

An ordinal is relative to its tree, so the table row is:

```
global_row = leaf_base[tree] + ordinal
```

Tree 1, ordinal 1 -> `leaf_base[1] + 1` = `3 + 1` = global row 4.


## 4. Prediction

Input: `x[5] = 250.0`, `x[12] = 1.0`, `x[2] = NaN`.

### Tree 0

`nd = nodes + node_base[0]` = `nodes + 0`. Start at `i = 0`.

**i = 0**: flags `0x4005`, bit15 = 0, internal.
- feature = `0x4005 & 0x3FFF` = 5, so `v = x[5] = 250.0`
- `250.0 < 100.0` is false -> right
- `i = nd[0].left + (0 ^ 1)` = `1 + 1` = **2**

**i = 2**: flags `0x000C`, internal.
- feature = 12, so `v = x[12] = 1.0`
- `1.0 < 3.5` is true -> left
- `i = nd[2].left + (1 ^ 1)` = `3 + 0` = **3**

**i = 3**: flags `0x8001`, bit15 = 1, leaf. Ordinal `0x8001 & 0x3FFF` = **1**.

```
global_row = leaf_base[0] + 1 = 0 + 1 = 1
row 1 = [-0.3, 0.8, 0.0]
```

### Tree 1

`nd = nodes + node_base[1]` = `nodes + 5`. Start at `i = 0`, which is
`nodes[5]` because indices are tree-local.

**i = 0**: flags `0x0002`, internal.
- feature = 2, so `v = x[2] = NaN`
- `NaN < 50.0` is false (any comparison with NaN is false)
- `v` is NaN but bit14 (DEFLEFT) is 0, so the missing value goes right
- `i = nd[0].left + 1` = `1 + 1` = **2**

**i = 2**: `nodes[7]`, flags `0x8001`, leaf, **ordinal 1**.

```
global_row = leaf_base[1] + 1 = 3 + 1 = 4
row 4 = [-0.1, 0.0, 0.3]
```

### Sum of the rows

```
tree 0:  [-0.3,  0.8,  0.0]
tree 1:  [-0.1,  0.0,  0.3]
        -----------------------
margin:  [-0.4,  0.8,  0.3]     -> argmax = class 1
```

The deployed model adds 300 rows the same way. There is no base score: the
exporter refuses a model whose `base_score` is not all zero (`check_model`),
so the sum starts at 0.

For int8 leaves the rows are summed as integers and multiplied by the header's
`leaf_scale` once at the end.


## 5. Runtime

```c
uint32_t ordinal    = gbdt_descend(nodes + node_base[t], x);  /* leaf within tree t */
uint32_t global_row = leaf_base[t] + ordinal;                 /* row in the table   */
const float *w      = leaves + global_row * n_classes;        /* n_classes weights  */
```

`GBDT_RESOLVE_GROUP` runs these three lines for eight trees and prefetches
each `w`, so the eight tree walks overlap with the eight leaf-row fetches.

Splitting the row into tree index plus ordinal is what lets it fit in the
8-byte node (section 1): the tree index is the loop variable and needs no
storage, and the ordinal fits in 14 bits.


## 6. On-disk layout

```
offset   section       contents
------------------------------------------------------------------
0        header        52 B: leaf_fmt,
                       n_trees, n_nodes, n_leaves, n_classes,
                       n_features, leaf_scale, four section offsets,
                       file_size, per_class; 12 B zero padding
64       node_base     uint32[n_trees + 1]
...      leaf_base     uint32[n_trees + 1]
...      nodes         gbdt_node[n_nodes]        (8 B each)
...      leaves        [n_leaves][n_classes]     (4/2/1 B per element)
```

Every section is 64-byte aligned, and everything is little-endian. The header
is written with `struct.pack("<6If6I", ...)` and read as `struct gbdt_header`;
both are 52 bytes, followed by 12 zero bytes. The blob has no magic number or
version field. `per_class` = 1 marks the one-tree-per-class model, which
stores one fp32 value per leaf instead of a class vector.

For the deployed model the node array is 290 KiB, and the leaf table is
8.6 MiB at fp32, 4.3 MiB at fp16 and 2.1 MiB at int8. The leaf table is
nearly all of the memory, which is why there are three encodings.
