# ---------------------------------------------------------------------------
# GBDT inference: arm/gbdt.c + arm/gbdt_bench.c
# ---------------------------------------------------------------------------

if get_option('build_gbdt')
    cc = meson.get_compiler('c')

    gbdt_deps = [
        dependency('threads'),
        cc.find_library('m', required : false),
    ]

    gbdt_c_args = []

    # -O3 turns on unroll-and-jam, which fuses pairs of trees into one class
    # loop (acc[c] += w_j[c] + w_j+1[c]) that the vectorizer then leaves
    # scalar; perf showed that scalar loop taking about half the cycles of a
    # 100-tree int8 predict while the vectorized copy sat cold.
    if cc.has_argument('-fno-loop-unroll-and-jam')
        gbdt_c_args += '-fno-loop-unroll-and-jam'
    endif

    # A78AE implements FEAT_FP16, which turns the fp16 leaf path's widening load
    # into a single fcvtl instead of the software fallback in gbdt.c. Only ask
    # for it if the compiler in front of us actually accepts it, so the same
    # meson.build still configures on the x86 host.
    if host_machine.cpu_family() == 'aarch64'
        foreach arg : ['-mcpu=cortex-a78ae']
            if cc.has_argument(arg)
                gbdt_c_args += arg
            endif
        endforeach
    endif

    gbdt_lib = static_library('gbdt',
        ['gbdt.c'],
        dependencies : gbdt_deps,
        c_args       : gbdt_c_args,
    )

    gbdt_dep = declare_dependency(
        link_with           : gbdt_lib,
        dependencies        : gbdt_deps,
        include_directories : include_directories('.'),
    )

    executable('gbdt_bench',
        ['gbdt_bench.c'],
        dependencies : [gbdt_dep],
        c_args       : gbdt_c_args,
        install      : false,
    )

    # The traversal mechanism under test. gbdt_bench above is the shipping
    # configuration (group=8, prefetch on); these three take it apart so the
    # overlap and the prefetch instruction can be attributed separately:
    #
    #   g8_nopf   grouped, no explicit prefetch -- the two-phase split alone
    #   g1_pf     no grouping, prefetch immediately before use -- no lead time
    #   g1_nopf   the naive loop: one dependent leaf load per tree, serial
    #
    # Each needs its own gbdt.c object, so the library is rebuilt per variant.
    foreach v : [['g8_nopf', 8, 0], ['g1_pf', 1, 1], ['g1_nopf', 1, 0]]
        v_args = gbdt_c_args + [
            '-DGBDT_GROUP=@0@'.format(v[1]),
            '-DGBDT_PREFETCH=@0@'.format(v[2]),
        ]
        executable('gbdt_bench_' + v[0],
            ['gbdt_bench.c', 'gbdt.c'],
            dependencies : gbdt_deps,
            c_args       : v_args,
            include_directories : include_directories('.'),
            install      : false,
        )
    endforeach

    # Tree walk only: skips every leaf-row read and add, so its gap to
    # gbdt_bench is the time the leaves add. Margins are meaningless; time it,
    # never --verify it.
    executable('gbdt_bench_walk',
        ['gbdt_bench.c', 'gbdt.c'],
        dependencies : gbdt_deps,
        c_args       : gbdt_c_args + ['-DGBDT_WALK_ONLY=1'],
        include_directories : include_directories('.'),
        install      : false,
    )

    features_lib = static_library('flow_features',
        ['flow/flow_features.c'],
        c_args : gbdt_c_args,
    )

    features_dep = declare_dependency(
        link_with           : features_lib,
        include_directories : include_directories('flow'),
    )

    # Optional on the host, required by classifier.
    dpdk_dep = dependency('libdpdk', required : get_option('build_arm'))
    if dpdk_dep.found()
        flow_store_lib = static_library('flow_store',
            ['flow/flow_store.c', 'flow/hash_runtime.c'],
            dependencies : dpdk_dep,
        )
        flow_store_dep = declare_dependency(
            link_with : flow_store_lib,
            dependencies : dpdk_dep,
            include_directories : include_directories('flow'),
        )
    endif
endif

# ---------------------------------------------------------------------------
# DOCA datapath: classifier
# ---------------------------------------------------------------------------

if get_option('build_arm')
    # Dependency set matches doca-samples-3.2.2/applications/eth_l2_fwd
    # (doca-common, doca-eth, doca-flow); no DPDK, no DevX.
    arm_deps = [
        dependency('doca-common'),
        dependency('doca-eth'),
        dependency('doca-flow'),
        dependency('threads'),
    ]

    # _GNU_SOURCE is defined by the sources themselves; it has to precede the
    # first include, so it cannot come from here.
    arm_c_args = [
        '-DDOCA_ALLOW_EXPERIMENTAL_API',
    ]

    # The classifier needs both halves: the DOCA datapath and the model runtime.
    # Built only when both gates are on.
    if get_option('build_gbdt')
        executable('classifier',
            ['classifier.c', 'rx_engine.c', 'flow/flow_offload.c'],
            dependencies        : [arm_deps, gbdt_dep, features_dep, flow_store_dep],
            # gbdt_c_args carries -march=armv8.2-a+fp16, which is what turns the
            # fp16 leaf load into a single fcvtl -- and fp16 is the default blob.
            c_args              : arm_c_args + gbdt_c_args,
            include_directories : include_directories('.'),
            install             : false,
        )
    else
        message('build_gbdt=false: skipping classifier (needs the GBDT runtime)')
    endif
endif
