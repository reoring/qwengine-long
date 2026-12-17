# RTX PRO 6000 Turbo changes by SSHdotCodes (Apache-2.0); see NOTICE.
add_library(qwengine_io STATIC
  ple_store.cpp
)
qwengine_internal_includes(qwengine_io)
target_link_libraries(qwengine_io PUBLIC qwengine_core spdlog::spdlog)
