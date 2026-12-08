add_executable(ninfer cli/main.cpp)
ninfer_internal_includes(ninfer)
target_link_libraries(ninfer PRIVATE
  ninfer_engine
  ninfer_product_config
  ninfer_product_logging
  ninfer_product_prompt_input)

if(NINFER_ENABLE_DISTRIBUTED)
  add_executable(ninfer-worker worker/main.cpp)
  ninfer_internal_includes(ninfer-worker)
  target_link_libraries(ninfer-worker PRIVATE ninfer_engine ninfer_runtime_distributed)
endif()

add_executable(ninfer-serve serve/main.cpp)
ninfer_internal_includes(ninfer-serve)
target_link_libraries(ninfer-serve PRIVATE ninfer_serve ninfer_product_logging)

add_executable(ninfer-perplexity
  perplexity/main.cpp
  perplexity/options.cpp
  perplexity/report.cpp
  perplexity/corpus.cpp
  perplexity/evaluation.cpp)
ninfer_internal_includes(ninfer-perplexity)
target_link_libraries(ninfer-perplexity PRIVATE
  ninfer_engine ninfer_product_config ninfer_product_logging ninfer::json)

# Windows port addition: single unified executable (serve|chat|perplexity), busybox style.
add_library(ninfer_cli_obj OBJECT cli/main.cpp)
ninfer_internal_includes(ninfer_cli_obj)
target_compile_definitions(ninfer_cli_obj PRIVATE NINFER_APP_MAIN=cli_app_main)
target_link_libraries(ninfer_cli_obj PRIVATE ninfer_engine ninfer_product_config ninfer_product_logging ninfer_product_prompt_input)

add_library(ninfer_serve_obj OBJECT serve/main.cpp)
ninfer_internal_includes(ninfer_serve_obj)
target_compile_definitions(ninfer_serve_obj PRIVATE NINFER_APP_MAIN=serve_app_main)
target_link_libraries(ninfer_serve_obj PRIVATE ninfer_serve ninfer_product_logging ninfer_engine)

add_library(ninfer_perplexity_obj OBJECT
  perplexity/main.cpp
  perplexity/options.cpp
  perplexity/report.cpp
  perplexity/corpus.cpp
  perplexity/evaluation.cpp)
ninfer_internal_includes(ninfer_perplexity_obj)
target_compile_definitions(ninfer_perplexity_obj PRIVATE NINFER_APP_MAIN=perplexity_app_main)
target_link_libraries(ninfer_perplexity_obj PRIVATE ninfer_engine ninfer_product_config ninfer_product_logging ninfer::json)

add_executable(ninfer-unified unified/main.cpp
  $<TARGET_OBJECTS:ninfer_cli_obj>
  $<TARGET_OBJECTS:ninfer_serve_obj>
  $<TARGET_OBJECTS:ninfer_perplexity_obj>)
ninfer_internal_includes(ninfer-unified)
target_link_libraries(ninfer-unified PRIVATE
  ninfer_engine
  ninfer_serve
  ninfer_product_config
  ninfer_product_logging
  ninfer_product_prompt_input
  ninfer::json)
set_target_properties(ninfer-unified PROPERTIES OUTPUT_NAME ninfer-omni)
