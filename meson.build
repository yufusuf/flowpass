project('flow-extractor',
    version : '0.1.0',
    meson_version : '>= 0.61.2',
    default_options : ['buildtype=release'],
)

if get_option('build_arm') or get_option('build_gbdt')
    add_languages('c', native : false)
    subdir('arm')
endif

