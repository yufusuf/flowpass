/*
 * Vector-leaf GBDT inference for the BlueField-3 Arm cores.
 *
 * Runs an XGBoost `multi_strategy=multi_output_tree` multiclass model from a
 * flat, mmap-able blob produced by models/tree_classifier/export_gbdt.py.
 *
 */

#ifndef GBDT_H_
#define GBDT_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

#define GBDT_MAX_CLASSES 128u

	enum gbdt_leaf_fmt
	{
		GBDT_LEAF_FP32 = 0,
		GBDT_LEAF_FP16 = 1,
		GBDT_LEAF_INT8 = 2,
	};
	struct gbdt_node
	{
		float split;
		uint16_t left;
		uint16_t flags;
	};

#define GBDT_NODE_LEAF 0x8000u
#define GBDT_NODE_DEFLEFT 0x4000u
#define GBDT_NODE_PAYLOAD 0x3fffu

	struct gbdt_header
	{
		uint32_t leaf_fmt;
		uint32_t n_trees;
		uint32_t n_nodes;
		uint32_t n_leaves;
		uint32_t n_classes;
		uint32_t n_features;
		float leaf_scale;
		uint32_t off_node_base;
		uint32_t off_leaf_base;
		uint32_t off_nodes;
		uint32_t off_leaves;
		uint32_t file_size;
		uint32_t per_class;
	};

	struct gbdt
	{
		const struct gbdt_header *hdr;
		const uint32_t *node_base;
		const uint32_t *leaf_base;
		const struct gbdt_node *nodes;
		const void *leaves;

		uint32_t n_trees;
		uint32_t n_nodes;
		uint32_t n_classes;
		uint32_t n_features;
		uint32_t n_leaves;
		uint32_t leaf_width;
		enum gbdt_leaf_fmt fmt;
		float leaf_scale;

		void *map;
		size_t map_len;
		int hugepage;
	};

#define GBDT_LOAD_HUGEPAGE 0x1u

	int gbdt_load(struct gbdt *m, const char *path, unsigned flags);

	void gbdt_unload(struct gbdt *m);
	void gbdt_predict_margin(const struct gbdt *m, const float *x, float *out);

	int gbdt_argmax_conf(const float *margin, uint32_t n_classes, float *conf);

	const char *gbdt_fmt_name(enum gbdt_leaf_fmt fmt);

	const char *gbdt_traversal_desc(void);

	size_t gbdt_leaf_bytes(const struct gbdt *m);

#ifdef __cplusplus
}
#endif

#endif /* GBDT_H_ */
