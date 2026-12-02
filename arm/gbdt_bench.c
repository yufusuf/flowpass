/*
 * Verification and measurement harness for arm/gbdt.c.
 *
 *
 *   --verify   replay every golden row and compare against the margins XGBoost
 *              itself produced on the host. fp32 must agree to ~1e-5; fp16 and
 *              int8 report what their encoding costs. Nothing the bench prints
 *              means anything until this passes on the Arm.
 *
 *   (default)  per-inference latency percentiles and aggregate throughput at N
 *              pinned cores sharing one model. The curve of flows/s against
 *              core count is the measurement this whole exercise exists for:
 *              the leaf table is 12 MiB at fp32 against BF3's 16 MB LLC, so
 *              where that curve stops scaling is the LLC-contention result from
 *              bf3-payload-free-etc-design.md §6.2.
 *
 * Usage:
 *   gbdt_bench -m gbdt_k16_fp32.blob -g golden_k16.bin --verify
 *   gbdt_bench -m gbdt_k16_int8.blob -g golden_k16.bin -w 8 -n 200000 --huge
 */

#define _GNU_SOURCE

#include "gbdt.h"

#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define GOLDEN_MAGIC "GBDTGLD1"
#define GOLDEN_HDR 32u
#define MAX_WORKERS 64
#define CACHELINE 64

/*
 * Latency goes into a log-scale histogram rather than an array of samples. 200k
 * samples would be 1.6 MB per thread of writes competing for the same LLC the
 * model is trying to stay in -- the harness would corrupt its own measurement.
 * 4 mantissa bits gives ~6% bucket resolution in 4 KiB, which stays in L1.
 */
#define HIST_BITS 4
#define HIST_BUCKETS (64u * (1u << HIST_BITS))

struct golden
{
	void *map;
	size_t map_len;
	uint32_t n_rows;
	uint32_t n_features;
	uint32_t n_classes;
	const float *x;      /* [n_rows][n_features] */
	const float *margin; /* [n_rows][n_classes] */
	const int32_t *y;    /* [n_rows] */
};

struct worker
{
	pthread_t thread;
	const struct gbdt *model;
	const struct golden *g;
	const uint32_t *order; /* shared permutation of row indices */
	uint32_t start;        /* this worker's offset into it */
	uint64_t iters;
	uint16_t core;
	int pin;
	int started;

	uint64_t elapsed_ns;
	uint64_t hist[HIST_BUCKETS];
	uint64_t checksum; /* keeps the optimiser from deleting the work */
} __attribute__((aligned(CACHELINE)));

static volatile int pressure_stop;

/* --- time and histogram -------------------------------------------------- */

static inline uint64_t now_ns(void) {
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static inline unsigned hist_bucket(uint64_t ns) {
	unsigned msb, sub;

	if (ns < (1u << HIST_BITS))
		return (unsigned)ns;

	msb = 63u - (unsigned)__builtin_clzll(ns);
	sub = (unsigned)((ns >> (msb - HIST_BITS)) & ((1u << HIST_BITS) - 1u));
	return msb * (1u << HIST_BITS) + sub;
}

/* Lower edge of a bucket, in nanoseconds. */
static uint64_t hist_value(unsigned b) {
	unsigned msb = b >> HIST_BITS;
	unsigned sub = b & ((1u << HIST_BITS) - 1u);

	if (msb < HIST_BITS)
		return b;
	return ((uint64_t)(1u << HIST_BITS) + sub) << (msb - HIST_BITS);
}

static double hist_pct(const uint64_t *h, uint64_t total, double p) {
	uint64_t want = (uint64_t)(p * (double)total);
	uint64_t seen = 0;
	unsigned b;

	for (b = 0; b < HIST_BUCKETS; b++) {
		seen += h[b];
		if (seen >= want)
			return (double)hist_value(b) / 1000.0; /* us */
	}
	return -1.0;
}

/* --- golden set ---------------------------------------------------------- */

static int golden_load(struct golden *g, const char *path) {
	uint32_t hdr[6];
	struct stat st;
	size_t need;
	int fd;

	memset(g, 0, sizeof(*g));

	fd = open(path, O_RDONLY);
	if (fd < 0) {
		fprintf(stderr, "open %s: %s\n", path, strerror(errno));
		return -1;
	}
	if (fstat(fd, &st) != 0 || (size_t)st.st_size < GOLDEN_HDR) {
		fprintf(stderr, "%s: too short to be a golden set\n", path);
		close(fd);
		return -1;
	}

	g->map_len = (size_t)st.st_size;
	g->map = mmap(NULL, g->map_len, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
	close(fd);
	if (g->map == MAP_FAILED) {
		fprintf(stderr, "mmap %s: %s\n", path, strerror(errno));
		g->map = NULL;
		return -1;
	}

	if (memcmp(g->map, GOLDEN_MAGIC, 8) != 0) {
		fprintf(stderr, "%s: bad magic, not a golden set\n", path);
		goto fail;
	}
	memcpy(hdr, (const char *)g->map + 8, sizeof(uint32_t) * 3);
	g->n_rows = hdr[0];
	g->n_features = hdr[1];
	g->n_classes = hdr[2];

	need = GOLDEN_HDR + (size_t)g->n_rows * (g->n_features + g->n_classes) * sizeof(float) +
	       (size_t)g->n_rows * sizeof(int32_t);
	if (g->n_rows == 0 || need > g->map_len) {
		fprintf(stderr, "%s: header wants %zu bytes, file is %zu\n", path, need, g->map_len);
		goto fail;
	}

	g->x = (const float *)((const char *)g->map + GOLDEN_HDR);
	g->margin = g->x + (size_t)g->n_rows * g->n_features;
	g->y = (const int32_t *)(g->margin + (size_t)g->n_rows * g->n_classes);
	return 0;

fail:
	munmap(g->map, g->map_len);
	memset(g, 0, sizeof(*g));
	return -1;
}

static void golden_unload(struct golden *g) {
	if (g->map != NULL)
		munmap(g->map, g->map_len);
	memset(g, 0, sizeof(*g));
}

/* --- verify -------------------------------------------------------------- */

/*
 * Replay the whole golden set and account for every way the Arm can disagree
 * with the host: raw margin error, verdict flips, and the accuracy actually
 * delivered against the true labels. The last one is what matters -- a large
 * margin error that never changes an argmax costs nothing, and int8 is expected
 * to produce exactly that.
 */
static int verify(const struct gbdt *m, const struct golden *g, const double *taus, int n_taus) {
	float margin[GBDT_MAX_CLASSES];
	double sum_sq = 0.0;
	float worst = 0.0f;
	uint32_t worst_row = 0, worst_cls = 0;
	uint64_t agree = 0, correct = 0, ref_correct = 0;
	uint32_t r, c;
	int t;

	uint64_t *gate_n = calloc((size_t)n_taus, sizeof(*gate_n));
	uint64_t *gate_ok = calloc((size_t)n_taus, sizeof(*gate_ok));

	if (gate_n == NULL || gate_ok == NULL) {
		free(gate_n);
		free(gate_ok);
		return -1;
	}

	for (r = 0; r < g->n_rows; r++) {
		const float *x = g->x + (size_t)r * g->n_features;
		const float *ref = g->margin + (size_t)r * g->n_classes;
		float conf = 0.0f;
		int arg, ref_arg = 0;

		gbdt_predict_margin(m, x, margin);

		for (c = 0; c < g->n_classes; c++) {
			float d = fabsf(margin[c] - ref[c]);

			sum_sq += (double)d * (double)d;
			if (d > worst) {
				worst = d;
				worst_row = r;
				worst_cls = c;
			}
			if (ref[c] > ref[ref_arg])
				ref_arg = (int)c;
		}

		arg = gbdt_argmax_conf(margin, g->n_classes, &conf);
		agree += (arg == ref_arg);
		correct += (arg == g->y[r]);
		ref_correct += (ref_arg == g->y[r]);

		for (t = 0; t < n_taus; t++) {
			if (conf >= (float)taus[t]) {
				gate_n[t]++;
				gate_ok[t] += (arg == g->y[r]);
			}
		}
	}

	printf("verify: %u rows, %u classes, %s leaves\n", g->n_rows, g->n_classes, gbdt_fmt_name(m->fmt));
	printf("  margin error   max %.3g (row %u class %u)   rms %.3g\n", worst, worst_row, worst_cls,
	       sqrt(sum_sq / ((double)g->n_rows * g->n_classes)));
	printf("  argmax agrees  %.3f%% of rows\n", 100.0 * (double)agree / g->n_rows);
	printf("  accuracy       %.2f%% here vs %.2f%% from XGBoost (%+.2f pt)\n", 100.0 * (double)correct / g->n_rows,
	       100.0 * (double)ref_correct / g->n_rows, 100.0 * ((double)correct - (double)ref_correct) / g->n_rows);

	printf("  confidence gate (T1 keeps, rest escalates to T2):\n");
	for (t = 0; t < n_taus; t++) {
		double cov = (double)gate_n[t] / g->n_rows;

		printf("    tau=%.2f  coverage %5.1f%%  accepted-acc %5.2f%%  "
		       "escalate %5.1f%%\n",
		       taus[t], 100.0 * cov, gate_n[t] ? 100.0 * (double)gate_ok[t] / gate_n[t] : 0.0,
		       100.0 * (1.0 - cov));
	}

	free(gate_n);
	free(gate_ok);

	/* Only fp32 is expected to reproduce XGBoost; the others are being
	 * priced, not gated. */
	if (m->fmt == GBDT_LEAF_FP32 && worst > 1e-4f) {
		fprintf(stderr, "FAIL: fp32 margin error %.3g exceeds 1e-4\n", worst);
		return -1;
	}
	return 0;
}

/* --- measure ------------------------------------------------------------- */

static void *bench_thread(void *arg) {
	struct worker *w = arg;
	const struct golden *g = w->g;
	float margin[GBDT_MAX_CLASSES];
	uint64_t i, t0, t1, start;
	uint32_t pos = w->start;

	if (w->pin) {
		cpu_set_t set;

		CPU_ZERO(&set);
		CPU_SET(w->core, &set);
		if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0)
			fprintf(stderr, "warning: failed to pin to core %u\n", w->core);
	}

	/* Warm up without recording: page faults and the first pass over the
	 * node array are startup cost, not steady-state cost. */
	for (i = 0; i < 64; i++) {
		gbdt_predict_margin(w->model, g->x + (size_t)w->order[pos] * g->n_features, margin);
		pos = (pos + 1) % g->n_rows;
	}

	/* Two clock reads per iteration rather than one, so the recorded
	 * interval is the inference and nothing else. ~50 ns of vDSO against a
	 * multi-microsecond inference is worth the clean attribution. */
	start = now_ns();
	for (i = 0; i < w->iters; i++) {
		t0 = now_ns();
		gbdt_predict_margin(w->model, g->x + (size_t)w->order[pos] * g->n_features, margin);
		t1 = now_ns();
		w->hist[hist_bucket(t1 - t0)]++;

		w->checksum += (uint64_t)gbdt_argmax_conf(margin, g->n_classes, NULL);
		pos = (pos + 1) % g->n_rows;
	}
	w->elapsed_ns = now_ns() - start;

	return NULL;
}

/*
 * Stand-in for the packet landing zone: stream over a buffer of the given size
 * so the model is not measured against an otherwise idle LLC. Without this the
 * contention numbers describe a DPU that is not doing its job.
 */
static void *pressure_thread(void *arg) {
	size_t bytes = *(const size_t *)arg;
	volatile uint64_t *buf = malloc(bytes);
	size_t n = bytes / sizeof(*buf);
	size_t i;

	if (buf == NULL) {
		fprintf(stderr, "warning: could not allocate %zu MiB of pressure\n", bytes / (1u << 20));
		return NULL;
	}

	while (!pressure_stop)
		for (i = 0; i < n && !pressure_stop; i += 8)
			buf[i] = buf[i] + 1;

	free((void *)buf);
	return NULL;
}

static void measure(const struct gbdt *m, const struct golden *g, uint16_t workers, uint16_t first_core, int pin,
		    uint64_t iters, size_t pressure) {
	struct worker *w = aligned_alloc(CACHELINE, sizeof(*w) * workers);
	uint32_t *order = malloc(sizeof(*order) * g->n_rows);
	pthread_t press;
	int have_press = 0;
	uint64_t total_hist[HIST_BUCKETS];
	uint64_t total_iters = 0;
	double max_elapsed = 0.0;
	uint32_t i;

	if (w == NULL || order == NULL) {
		fprintf(stderr, "out of memory\n");
		free(w);
		free(order);
		return;
	}
	memset(w, 0, sizeof(*w) * workers);
	memset(total_hist, 0, sizeof(total_hist));

	/* A fixed row order would let the LLC learn the leaf working set and
	 * flatter the result. Shuffle once, share it, and give each worker a
	 * different starting offset so they do not march in lockstep either. */
	for (i = 0; i < g->n_rows; i++)
		order[i] = i;
	srand(1);
	for (i = g->n_rows; i > 1; i--) {
		uint32_t j = (uint32_t)rand() % i;
		uint32_t tmp = order[i - 1];

		order[i - 1] = order[j];
		order[j] = tmp;
	}

	if (pressure > 0) {
		pressure_stop = 0;
		have_press = pthread_create(&press, NULL, pressure_thread, &pressure) == 0;
	}

	for (i = 0; i < workers; i++) {
		w[i].model = m;
		w[i].g = g;
		w[i].order = order;
		w[i].start = (uint32_t)((uint64_t)i * g->n_rows / workers);
		w[i].iters = iters;
		w[i].core = (uint16_t)(first_core + i);
		w[i].pin = pin;
		if (pthread_create(&w[i].thread, NULL, bench_thread, &w[i]) != 0) {
			fprintf(stderr, "failed to spawn worker %u\n", i);
			w[i].iters = 0;
			continue;
		}
		w[i].started = 1;
	}
	for (i = 0; i < workers; i++)
		if (w[i].started)
			pthread_join(w[i].thread, NULL);

	pressure_stop = 1;
	if (have_press)
		pthread_join(press, NULL);

	for (i = 0; i < workers; i++) {
		unsigned b;

		for (b = 0; b < HIST_BUCKETS; b++)
			total_hist[b] += w[i].hist[b];
		total_iters += w[i].iters;
		if ((double)w[i].elapsed_ns > max_elapsed)
			max_elapsed = (double)w[i].elapsed_ns;
	}

	{
		double secs = max_elapsed / 1e9;
		double kflows = total_iters / secs / 1000.0;

		printf("%-5s w=%-3u  p50 %8.2f us  p90 %8.2f us  p99 %8.2f us  "
		       "p999 %8.2f us  |  %9.1f kflows/s  %7.1f kflows/s/core\n",
		       gbdt_fmt_name(m->fmt), workers, hist_pct(total_hist, total_iters, 0.50),
		       hist_pct(total_hist, total_iters, 0.90), hist_pct(total_hist, total_iters, 0.99),
		       hist_pct(total_hist, total_iters, 0.999), kflows, kflows / workers);
	}

	free(order);
	free(w);
}

/* --- main ---------------------------------------------------------------- */

static void usage(const char *argv0) {
	fprintf(stderr,
		"usage: %s -m MODEL.blob -g GOLDEN.bin [options]\n"
		"\n"
		"  -m, --model PATH    blob from export_gbdt.py\n"
		"  -g, --golden PATH   golden set from export_gbdt.py\n"
		"  -v, --verify        check margins against XGBoost and exit\n"
		"  -w, --workers N     threads, or 0 to sweep 1,2,4,8,.. (default 1)\n"
		"  -c, --first-core N  pin worker i to core N+i (default 0)\n"
		"      --no-pin        leave placement to the scheduler\n"
		"  -n, --iters N       inferences per worker (default 100000)\n"
		"      --huge          back the model with transparent huge pages\n"
		"      --pressure MB   stream over an MB buffer to contend for the LLC\n",
		argv0);
}

int main(int argc, char **argv) {
	static const double taus[] = {0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99};
	static const struct option lopt[] = {
	    {"model", required_argument, NULL, 'm'},
	    {"golden", required_argument, NULL, 'g'},
	    {"verify", no_argument, NULL, 'v'},
	    {"workers", required_argument, NULL, 'w'},
	    {"first-core", required_argument, NULL, 'c'},
	    {"iters", required_argument, NULL, 'n'},
	    {"no-pin", no_argument, NULL, 1},
	    {"huge", no_argument, NULL, 2},
	    {"pressure", required_argument, NULL, 3},
	    {"help", no_argument, NULL, 'h'},
	    {NULL, 0, NULL, 0},
	};
	const char *model_path = NULL, *golden_path = NULL;
	uint16_t workers = 1, first_core = 0;
	uint64_t iters = 100000;
	size_t pressure = 0;
	unsigned load_flags = 0;
	bool do_verify = false;
	int pin = 1, opt, rc = 0;
	struct golden g;
	struct gbdt m;

	while ((opt = getopt_long(argc, argv, "m:g:vw:c:n:h", lopt, NULL)) != -1) {
		switch (opt) {
		case 'm':
			model_path = optarg;
			break;
		case 'g':
			golden_path = optarg;
			break;
		case 'v':
			do_verify = true;
			break;
		case 'w':
			workers = (uint16_t)atoi(optarg);
			break;
		case 'c':
			first_core = (uint16_t)atoi(optarg);
			break;
		case 'n':
			iters = strtoull(optarg, NULL, 10);
			break;
		case 1:
			pin = 0;
			break;
		case 2:
			load_flags |= GBDT_LOAD_HUGEPAGE;
			break;
		case 3:
			pressure = (size_t)atoi(optarg) << 20;
			break;
		default:
			usage(argv[0]);
			return opt == 'h' ? 0 : 2;
		}
	}

	if (model_path == NULL || golden_path == NULL) {
		usage(argv[0]);
		return 2;
	}
	if (workers > MAX_WORKERS) {
		fprintf(stderr, "at most %u workers\n", MAX_WORKERS);
		return 2;
	}

	if (gbdt_load(&m, model_path, load_flags) != 0)
		return 1;
	if (golden_load(&g, golden_path) != 0) {
		gbdt_unload(&m);
		return 1;
	}

	if (g.n_features != m.n_features || g.n_classes != m.n_classes) {
		fprintf(stderr,
			"golden set is %u features x %u classes, model is "
			"%u x %u -- they are from different exports\n",
			g.n_features, g.n_classes, m.n_features, m.n_classes);
		rc = 1;
		goto out;
	}

	printf("model  %s\n", model_path);
	printf("       %u trees, %u nodes, %u leaves x %u values, %u classes, %u features\n", m.n_trees, m.n_nodes,
	       m.n_leaves, m.leaf_width, m.n_classes, m.n_features);
	printf("       %s leaves, %.2f MiB (%.0f%% of BF3's 16 MB LLC)%s\n", gbdt_fmt_name(m.fmt),
	       gbdt_leaf_bytes(&m) / 1048576.0, 100.0 * gbdt_leaf_bytes(&m) / (16.0 * 1048576.0),
	       m.hugepage ? ", huge pages" : "");
	printf("       traversal %s\n\n", gbdt_traversal_desc());

	if (do_verify) {
		rc = verify(&m, &g, taus, (int)(sizeof(taus) / sizeof(taus[0]))) != 0;
		goto out;
	}

	if (pressure > 0)
		printf("contending against %zu MiB of streaming traffic\n", pressure >> 20);

	if (workers == 0) {
		long online = sysconf(_SC_NPROCESSORS_ONLN);
		uint16_t cap = (online > 0 && online < MAX_WORKERS) ? (uint16_t)online : MAX_WORKERS;
		uint16_t n;

		for (n = 1; n < cap; n *= 2)
			measure(&m, &g, n, first_core, pin, iters, pressure);
		measure(&m, &g, cap, first_core, pin, iters, pressure);
	}
	else {
		measure(&m, &g, workers, first_core, pin, iters, pressure);
	}

out:
	golden_unload(&g);
	gbdt_unload(&m);
	return rc;
}
