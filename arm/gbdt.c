#define _GNU_SOURCE

#include "gbdt.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define GBDT_STR_(x) #x
#define GBDT_STR(x) GBDT_STR_(x)

#ifndef GBDT_GROUP
#define GBDT_GROUP 8
#endif

#ifndef GBDT_PREFETCH
#define GBDT_PREFETCH 1
#endif

/* Bench-only: walk the trees but skip every leaf row. See gbdt_predict_walk. */
#ifndef GBDT_WALK_ONLY
#define GBDT_WALK_ONLY 0
#endif

#if GBDT_PREFETCH
#define GBDT_PF(w)                                                                                                     \
	do {                                                                                                           \
		__builtin_prefetch((w), 0, 3);                                                                         \
		__builtin_prefetch((const char *)(w) + 64, 0, 3);                                                      \
	} while (0)
#else
#define GBDT_PF(w) ((void)(w))
#endif

/* A per-class leaf is one float: one line, so prefetching a second is waste. */
#if GBDT_PREFETCH
#define GBDT_PF1(w) __builtin_prefetch((w), 0, 3)
#else
#define GBDT_PF1(w) ((void)(w))
#endif

const char *gbdt_traversal_desc(void) {
	return "group=" GBDT_STR(GBDT_GROUP) " prefetch=" GBDT_STR(GBDT_PREFETCH)
#if GBDT_WALK_ONLY
	    " walk-only (no leaf reads, margins meaningless)"
#endif
	    ;
}

/* --- fp16 ---------------------------------------------------------------- */

#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)

/* A78AE has FEAT_FP16; the widening load is a single fcvtl. */
typedef __fp16 gbdt_half;
#define GBDT_HALF(p, i) ((float)(p)[i])
#else
typedef uint16_t gbdt_half;

static inline float gbdt_half_to_float(uint16_t h) {
	const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
	const int32_t exp = (h >> 10) & 0x1f;
	uint32_t man = h & 0x3ffu;
	uint32_t bits;
	float f;

	if (exp == 0) {
		if (man == 0) {
			bits = sign;
		}
		else {
			int k = 0;

			while (!(man & 0x400u)) {
				man <<= 1;
				k++;
			}
			bits = sign | ((uint32_t)(113 - k) << 23) | ((man & 0x3ffu) << 13);
		}
	}
	else if (exp == 31) {
		bits = sign | 0x7f800000u | (man << 13);
	}
	else {
		bits = sign | ((uint32_t)(exp + 112) << 23) | (man << 13);
	}

	memcpy(&f, &bits, sizeof(f));
	return f;
}

#define GBDT_HALF(p, i) gbdt_half_to_float((p)[i])

#endif

/* --- traversal ----------------------------------------------------------- */

static inline uint32_t gbdt_descend(const struct gbdt_node *restrict nd, const float *restrict x) {
	uint32_t i = 0;

	for (;;) {
		const uint16_t f = nd[i].flags;
		float v;
		unsigned left;

		if (f & GBDT_NODE_LEAF)
			return f & GBDT_NODE_PAYLOAD;

		v = x[f & GBDT_NODE_PAYLOAD];
		left = (unsigned)(v < nd[i].split) | ((unsigned)(v != v) & (unsigned)((f & GBDT_NODE_DEFLEFT) != 0));

		/* Children are adjacent by construction: right == left + 1. */
		i = (uint32_t)nd[i].left + (left ^ 1u);
	}
}

#define GBDT_RESOLVE_GROUP(m, x, t0, n, rows, elem_t)                                                                  \
	do {                                                                                                           \
		uint32_t _j;                                                                                           \
		for (_j = 0; _j < (n); _j++) {                                                                         \
			const uint32_t _t = (t0) + _j;                                                                 \
			const uint32_t _leaf = (m)->leaf_base[_t] + gbdt_descend((m)->nodes + (m)->node_base[_t], x);  \
			const elem_t *_w = (const elem_t *)(m)->leaves + (size_t)_leaf * (m)->leaf_width;              \
			GBDT_PF(_w);                                                                                   \
			(rows)[_j] = _w;                                                                               \
		}                                                                                                      \
	} while (0)

static void gbdt_predict_fp32(const struct gbdt *m, const float *restrict x, float *restrict out) {
	const uint32_t C = m->n_classes;
	uint32_t t, c;

	for (c = 0; c < C; c++)
		out[c] = 0.0f;

	for (t = 0; t < m->n_trees; t += GBDT_GROUP) {
		const uint32_t n = (m->n_trees - t < GBDT_GROUP) ? m->n_trees - t : GBDT_GROUP;
		const float *rows[GBDT_GROUP];
		uint32_t j;

		GBDT_RESOLVE_GROUP(m, x, t, n, rows, float);

		for (j = 0; j < n; j++) {
			const float *const w = rows[j];

			for (c = 0; c < C; c++)
				out[c] += w[c];
		}
	}
}

static void gbdt_predict_fp16(const struct gbdt *m, const float *restrict x, float *restrict out) {
	const uint32_t C = m->n_classes;
	uint32_t t, c;

	for (c = 0; c < C; c++)
		out[c] = 0.0f;

	for (t = 0; t < m->n_trees; t += GBDT_GROUP) {
		const uint32_t n = (m->n_trees - t < GBDT_GROUP) ? m->n_trees - t : GBDT_GROUP;
		const gbdt_half *rows[GBDT_GROUP];
		uint32_t j;

		GBDT_RESOLVE_GROUP(m, x, t, n, rows, gbdt_half);

		for (j = 0; j < n; j++) {
			const gbdt_half *const w = rows[j];

			for (c = 0; c < C; c++)
				out[c] += GBDT_HALF(w, c);
		}
	}
}

static void gbdt_predict_int8(const struct gbdt *m, const float *restrict x, float *restrict out) {
	const uint32_t C = m->n_classes;
	const float scale = m->leaf_scale;
	int32_t acc[GBDT_MAX_CLASSES];
	uint32_t t, c;

	for (c = 0; c < C; c++)
		acc[c] = 0;

	for (t = 0; t < m->n_trees; t += GBDT_GROUP) {
		const uint32_t n = (m->n_trees - t < GBDT_GROUP) ? m->n_trees - t : GBDT_GROUP;
		const int8_t *rows[GBDT_GROUP];
		uint32_t j;

		GBDT_RESOLVE_GROUP(m, x, t, n, rows, int8_t);

		for (j = 0; j < n; j++) {
			const int8_t *const w = rows[j];

			for (c = 0; c < C; c++)
				acc[c] += w[c];
		}
	}

	for (c = 0; c < C; c++)
		out[c] = (float)acc[c] * scale;
}
static void gbdt_predict_per_class(const struct gbdt *m, const float *restrict x, float *restrict out) {
	const uint32_t C = m->n_classes;
	const float *const leaves = m->leaves;
	uint32_t t, c, cls = 0;

	for (c = 0; c < C; c++)
		out[c] = 0.0f;

	for (t = 0; t < m->n_trees; t += GBDT_GROUP) {
		const uint32_t n = (m->n_trees - t < GBDT_GROUP) ? m->n_trees - t : GBDT_GROUP;
		const float *vals[GBDT_GROUP];
		uint32_t j;

		for (j = 0; j < n; j++) {
			const uint32_t leaf = m->leaf_base[t + j] + gbdt_descend(m->nodes + m->node_base[t + j], x);

			vals[j] = leaves + leaf;
			GBDT_PF1(vals[j]);
		}

		for (j = 0; j < n; j++) {
			out[cls] += *vals[j];
			if (++cls == C)
				cls = 0;
		}
	}
}

#if GBDT_WALK_ONLY
static void gbdt_predict_walk(const struct gbdt *m, const float *restrict x, float *restrict out) {
	uint32_t sum = 0, t, c;

	for (t = 0; t < m->n_trees; t++)
		sum += m->leaf_base[t] + gbdt_descend(m->nodes + m->node_base[t], x);

	for (c = 0; c < m->n_classes; c++)
		out[c] = 0.0f;
	out[0] = (float)sum;
}
#endif

void gbdt_predict_margin(const struct gbdt *m, const float *x, float *out) {
#if GBDT_WALK_ONLY
	gbdt_predict_walk(m, x, out);
	return;
#endif
	if (m->leaf_width == 1) {
		gbdt_predict_per_class(m, x, out);
		return;
	}
	switch (m->fmt) {
	case GBDT_LEAF_FP32:
		gbdt_predict_fp32(m, x, out);
		break;
	case GBDT_LEAF_FP16:
		gbdt_predict_fp16(m, x, out);
		break;
	case GBDT_LEAF_INT8:
		gbdt_predict_int8(m, x, out);
		break;
	}
}

int gbdt_argmax_conf(const float *margin, uint32_t n_classes, float *conf) {
	float best = margin[0];
	int arg = 0;
	uint32_t c;

	for (c = 1; c < n_classes; c++) {
		if (margin[c] > best) {
			best = margin[c];
			arg = (int)c;
		}
	}

	if (conf != NULL) {
		double sum = 0.0;

		for (c = 0; c < n_classes; c++)
			sum += exp((double)margin[c] - (double)best);

		/* softmax of the winner: exp(0) / sum. */
		*conf = (float)(1.0 / sum);
	}

	return arg;
}

/* --- load ---------------------------------------------------------------- */

const char *gbdt_fmt_name(enum gbdt_leaf_fmt fmt) {
	switch (fmt) {
	case GBDT_LEAF_FP32:
		return "fp32";
	case GBDT_LEAF_FP16:
		return "fp16";
	case GBDT_LEAF_INT8:
		return "int8";
	}
	return "?";
}

static size_t gbdt_leaf_elem(enum gbdt_leaf_fmt fmt) {
	switch (fmt) {
	case GBDT_LEAF_FP32:
		return 4;
	case GBDT_LEAF_FP16:
		return 2;
	case GBDT_LEAF_INT8:
		return 1;
	}
	return 0;
}

size_t gbdt_leaf_bytes(const struct gbdt *m) {
	return (size_t)m->n_leaves * m->leaf_width * gbdt_leaf_elem(m->fmt);
}

#define GBDT_ERR(...)                                                                                                  \
	do {                                                                                                           \
		fprintf(stderr, "gbdt: " __VA_ARGS__);                                                                 \
		fputc('\n', stderr);                                                                                   \
	} while (0)

/* A region [off, off+len) must be 64-byte aligned and inside the blob. */
static int gbdt_region_ok(const char *what, uint32_t off, size_t len, size_t total) {
	if (off % 64u != 0) {
		GBDT_ERR("%s offset %u is not 64-byte aligned", what, off);
		return -1;
	}
	if (off > total || len > total - off) {
		GBDT_ERR("%s region [%u,%zu) escapes the %zu-byte blob", what, off, (size_t)off + len, total);
		return -1;
	}
	return 0;
}

static int gbdt_check_nodes(const struct gbdt *m) {
	uint32_t t;

	for (t = 0; t < m->n_trees; t++) {
		const struct gbdt_node *nd = m->nodes + m->node_base[t];
		const uint32_t n_nodes = m->node_base[t + 1] - m->node_base[t];
		const uint32_t n_leaves = m->leaf_base[t + 1] - m->leaf_base[t];
		uint32_t i;

		if (n_nodes == 0 || n_leaves == 0) {
			GBDT_ERR("tree %u has %u nodes / %u leaves", t, n_nodes, n_leaves);
			return -1;
		}

		for (i = 0; i < n_nodes; i++) {
			const uint16_t f = nd[i].flags;
			const uint16_t payload = f & GBDT_NODE_PAYLOAD;

			if (f & GBDT_NODE_LEAF) {
				if (payload >= n_leaves) {
					GBDT_ERR("tree %u node %u: leaf ordinal %u >= %u", t, i, payload, n_leaves);
					return -1;
				}
				continue;
			}

			if (payload >= m->n_features) {
				GBDT_ERR("tree %u node %u: feature %u >= %u", t, i, payload, m->n_features);
				return -1;
			}
			/* left and right == left + 1 must both be real nodes,
			 * and must descend, or descend() could loop forever. */
			if (nd[i].left <= i || (uint32_t)nd[i].left + 1 >= n_nodes) {
				GBDT_ERR("tree %u node %u: child %u out of (%u,%u)", t, i, nd[i].left, i, n_nodes - 1);
				return -1;
			}
		}
	}

	return 0;
}

int gbdt_load(struct gbdt *m, const char *path, unsigned flags) {
	struct gbdt_header hdr;
	struct stat st;
	void *base = MAP_FAILED;
	char *cur;
	size_t left, elem;
	uint32_t width;
	ssize_t got;
	int fd;

	memset(m, 0, sizeof(*m));

	fd = open(path, O_RDONLY);
	if (fd < 0) {
		GBDT_ERR("open %s: %s", path, strerror(errno));
		return -1;
	}
	if (fstat(fd, &st) != 0) {
		GBDT_ERR("stat %s: %s", path, strerror(errno));
		goto fail;
	}
	if ((size_t)st.st_size < sizeof(hdr)) {
		GBDT_ERR("%s is %lld bytes, too short for a header", path, (long long)st.st_size);
		goto fail;
	}
	if (read(fd, &hdr, sizeof(hdr)) != (ssize_t)sizeof(hdr)) {
		GBDT_ERR("read %s: %s", path, strerror(errno));
		goto fail;
	}

	if (hdr.leaf_fmt > GBDT_LEAF_INT8) {
		GBDT_ERR("%s: unknown leaf format %u", path, hdr.leaf_fmt);
		goto fail;
	}
	if (hdr.n_classes == 0 || hdr.n_classes > GBDT_MAX_CLASSES) {
		GBDT_ERR("%s: %u classes, runtime is built for at most %u "
			 "(raise GBDT_MAX_CLASSES)",
			 path, hdr.n_classes, GBDT_MAX_CLASSES);
		goto fail;
	}
	if (hdr.n_trees == 0 || hdr.n_features == 0 || hdr.n_nodes < hdr.n_trees || hdr.n_leaves < hdr.n_trees) {
		GBDT_ERR("%s: implausible shape (%u trees, %u nodes, %u leaves)", path, hdr.n_trees, hdr.n_nodes,
			 hdr.n_leaves);
		goto fail;
	}
	if (hdr.file_size > (size_t)st.st_size) {
		GBDT_ERR("%s: header claims %u bytes, file is %lld", path, hdr.file_size, (long long)st.st_size);
		goto fail;
	}
	if (hdr.per_class > 1 || (hdr.per_class && hdr.leaf_fmt != GBDT_LEAF_FP32)) {
		GBDT_ERR("%s: per_class=%u with %s leaves; per-class models are fp32 only", path, hdr.per_class,
			 gbdt_fmt_name((enum gbdt_leaf_fmt)hdr.leaf_fmt));
		goto fail;
	}
	width = hdr.per_class ? 1u : hdr.n_classes;

	elem = gbdt_leaf_elem((enum gbdt_leaf_fmt)hdr.leaf_fmt);
	if (gbdt_region_ok("node_base", hdr.off_node_base, ((size_t)hdr.n_trees + 1) * sizeof(uint32_t),
			   hdr.file_size) != 0 ||
	    gbdt_region_ok("leaf_base", hdr.off_leaf_base, ((size_t)hdr.n_trees + 1) * sizeof(uint32_t),
			   hdr.file_size) != 0 ||
	    gbdt_region_ok("nodes", hdr.off_nodes, (size_t)hdr.n_nodes * sizeof(struct gbdt_node), hdr.file_size) !=
		0 ||
	    gbdt_region_ok("leaves", hdr.off_leaves, (size_t)hdr.n_leaves * width * elem, hdr.file_size) != 0)
		goto fail;

	/* Anonymous rather than file-backed: see gbdt.h on GBDT_LOAD_HUGEPAGE. */
	base = mmap(NULL, hdr.file_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (base == MAP_FAILED) {
		GBDT_ERR("mmap %u bytes: %s", hdr.file_size, strerror(errno));
		goto fail;
	}
#ifdef MADV_HUGEPAGE
	if (flags & GBDT_LOAD_HUGEPAGE) {
		if (madvise(base, hdr.file_size, MADV_HUGEPAGE) != 0)
			GBDT_ERR("MADV_HUGEPAGE refused (%s); continuing on 4K "
				 "pages",
				 strerror(errno));
		else
			m->hugepage = 1;
	}
#else
	(void)flags;
#endif

	if (lseek(fd, 0, SEEK_SET) != 0) {
		GBDT_ERR("seek %s: %s", path, strerror(errno));
		goto fail;
	}
	cur = base;
	left = hdr.file_size;
	while (left > 0) {
		got = read(fd, cur, left);
		if (got < 0) {
			if (errno == EINTR)
				continue;
			GBDT_ERR("read %s: %s", path, strerror(errno));
			goto fail;
		}
		if (got == 0) {
			GBDT_ERR("%s: short read, %zu bytes missing", path, left);
			goto fail;
		}
		cur += got;
		left -= (size_t)got;
	}
	close(fd);
	fd = -1;

	m->map = base;
	m->map_len = hdr.file_size;
	m->hdr = base;
	m->node_base = (const uint32_t *)((const char *)base + hdr.off_node_base);
	m->leaf_base = (const uint32_t *)((const char *)base + hdr.off_leaf_base);
	m->nodes = (const struct gbdt_node *)((const char *)base + hdr.off_nodes);
	m->leaves = (const char *)base + hdr.off_leaves;
	m->n_trees = hdr.n_trees;
	m->n_nodes = hdr.n_nodes;
	m->n_leaves = hdr.n_leaves;
	m->leaf_width = width;
	m->n_classes = hdr.n_classes;
	m->n_features = hdr.n_features;
	m->fmt = (enum gbdt_leaf_fmt)hdr.leaf_fmt;
	m->leaf_scale = hdr.leaf_scale;

	if (m->node_base[0] != 0 || m->node_base[hdr.n_trees] != hdr.n_nodes || m->leaf_base[0] != 0 ||
	    m->leaf_base[hdr.n_trees] != hdr.n_leaves) {
		GBDT_ERR("%s: tree offset tables do not sum to the declared "
			 "node/leaf counts",
			 path);
		goto fail;
	}
	if (gbdt_check_nodes(m) != 0)
		goto fail;

	/* Fault the whole model in before anyone times anything. */
	{
		volatile size_t sink = 0;
		size_t off;

		for (off = 0; off < hdr.file_size; off += 4096)
			sink += (size_t)((const volatile char *)base)[off];
	}

	return 0;

fail:
	if (base != MAP_FAILED)
		munmap(base, hdr.file_size);
	if (fd >= 0)
		close(fd);
	memset(m, 0, sizeof(*m));
	return -1;
}

void gbdt_unload(struct gbdt *m) {
	if (m->map != NULL)
		munmap(m->map, m->map_len);
	memset(m, 0, sizeof(*m));
}
