cmake_minimum_required(VERSION 3.20)
project(qwen_local CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(QW_VULKAN "Build the Vulkan compute backend" OFF)
option(QW_CUDA "Build the CUDA compute backend" OFF)
option(QW_NATIVE "Optimize for the build machine (AVX-512 etc.)" ON)

add_executable(qwen
    src/main.cpp
    src/model.cpp
    src/safetensors.cpp
    src/tokenizer.cpp
    src/cpu_backend.cpp
    src/cpu_kernels.cpp
    src/gguf.cpp
    src/quant.cpp
    src/qwen4.cpp
    src/qwen4_cpu.cpp)

if(MSVC)
    target_compile_options(qwen PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/O2 /utf-8 /W3 /bigobj /fp:fast>)
    if(QW_NATIVE)
        target_compile_options(qwen PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/arch:AVX512>)
    endif()
else()
    target_compile_options(qwen PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -ffast-math>)
    if(QW_NATIVE)
        target_compile_options(qwen PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-march=native>)
    endif()
    find_package(Threads REQUIRED)
    target_link_libraries(qwen PRIVATE Threads::Threads)
endif()

if(QW_VULKAN)
    find_package(Vulkan REQUIRED COMPONENTS glslc)
    # name source defines
    set(QW_SHADERS
        "matmul_fp8|matmul_fp8.comp|"
        "matmul_fp8_swiglu|matmul_fp8.comp|-DSWIGLU"
        "matmul_fp8_expert|matmul_fp8.comp|-DEXPERT"
        "matmul_fp8_expert_swiglu|matmul_fp8.comp|-DEXPERT -DSWIGLU"
        "matmul_bf16|matmul_bf16.comp|"
        "dense_tile_pack_q8|dense_tile_pack.comp|-DC_Q8"
        "dense_tile_pack_f32|dense_tile_pack.comp|-DC_F32"
        "dense_coop_tile_gemm|dense_tile_gemm.comp|"
        "dense_tile_pack_i8_q8_kg0|dense_tile_pack_i8.comp|-DC_Q8 -DKGROUP=0"
        "dense_tile_pack_i8_f32_kg0|dense_tile_pack_i8.comp|-DC_F32 -DKGROUP=0"
        "dense_coop_tile_gemm_i8_kg0|dense_tile_gemm_i8.comp|-DKGROUP=0"
        "dense_coop_hc_up_mix_i8_kg0|dense_tile_gemm_i8.comp|-DKGROUP=0 -DHC_UP_MIX"
        "dense_tile_pack_i8_q8_kg256|dense_tile_pack_i8.comp|-DC_Q8 -DKGROUP=256"
        "dense_tile_pack_i8_f32_kg256|dense_tile_pack_i8.comp|-DC_F32 -DKGROUP=256"
        "dense_coop_tile_gemm_i8_kg256|dense_tile_gemm_i8.comp|-DKGROUP=256"
        "dense_coop_hc_up_mix_i8_kg256|dense_tile_gemm_i8.comp|-DKGROUP=256 -DHC_UP_MIX"
        "dn_prompt_prepare|dn_prompt_prepare.comp|"
        "dn_prompt_recurrence|dn_prompt_recurrence.comp|"
        "attention_coop_prefill|attention_prefill.comp|"
        "qsa_coop_prepare|qsa_prepare.comp|"
        "qsa_coop_scores|qsa_scores.comp|"
        "qsa_coop_select|qsa_select.comp|"
        "attention_coop_selected|attention_prefill.comp|-DSELECTED"
        "add_rmsnorm|add_rmsnorm.comp|"
        "conv1d|conv1d.comp|"
        "deltanet|deltanet.comp|"
        "gated_norm|gated_norm.comp|"
        "qk_norm_rope|qk_norm_rope.comp|"
        "attention|attention.comp|"
        "moe_combine|moe_combine.comp|"
        "moe_route_handoff|moe_route.comp|-DHANDOFF"
        "moe_route|moe_route.comp|"
        "decode_route_plan|decode_route_plan.comp|"
        "token_select|token_select.comp|"
        "moe_group|moe_group.comp|"
        "attn_combine|attn_combine.comp|"
        "comb_weights|comb_weights.comp|"
        "gemm_fp8|gemm_fp8.comp|"
        "gemm_fp8_swiglu|gemm_fp8.comp|-DSWIGLU"
        "gemm_fp8_expert|gemm_fp8.comp|-DEXPERT"
        "gemm_fp8_expert_swiglu|gemm_fp8.comp|-DEXPERT -DSWIGLU"
        "gemm_coop|gemm_coop.comp|"
        "gemm_coop_swiglu|gemm_coop.comp|-DSWIGLU"
        "gemm_coop_expert|gemm_coop.comp|-DEXPERT"
        "gemm_coop_expert_swiglu|gemm_coop.comp|-DEXPERT -DSWIGLU"
        # qwen4exp (GGUF quantization codecs, hyper-connections, PLE, QSA)
        "q4_matmul_alpha_beta|q4_matmul.comp|-DC_F32 -DWIDE -DALPHA_BETA"
        "q4_matmul_q8_decode1|q4_matmul.comp|-DC_Q8 -DDECODE_ROWS=1"
        "q4_matmul_q8_decode2|q4_matmul.comp|-DC_Q8 -DDECODE_ROWS=2"
        "q4_matmul_q8_decode3|q4_matmul.comp|-DC_Q8 -DDECODE_ROWS=3"
        "q4_matmul_q8_decode4|q4_matmul.comp|-DC_Q8 -DDECODE_ROWS=4"
        "q4_matmul_q8|q4_matmul.comp|-DC_Q8"
        "q4_matmul_q6k|q4_matmul.comp|-DC_Q6K"
        "q4_matmul_q8_swiglu|q4_matmul.comp|-DC_Q8 -DSWIGLU"
        "q4_matmul_f32|q4_matmul.comp|-DC_F32"
        "q4_matmul_f32_swiglu|q4_matmul.comp|-DC_F32 -DSWIGLU"
        "q4_matmul_wide_q8|q4_matmul.comp|-DC_Q8 -DWIDE"
        "q4_matmul_wide_f32|q4_matmul.comp|-DC_F32 -DWIDE"
        "attention_coop_selected_i8|attention_selected_i8.comp|"
        "mmq_pack_routes|mmq_quant.comp|-DSCATTER"
        "mmq_quant|mmq_quant.comp|"
        "mmq_expert_q4k|mmq_expert.comp|-DC_Q4K"
        "mmq_expert_q4k_swiglu|mmq_expert.comp|-DC_Q4K -DSWIGLU"
        "mmq_expert_q4k_swiglu_packed|mmq_expert.comp|-DC_Q4K -DSWIGLU -DPACKED_INPUT"
        "mmq_expert_q5k|mmq_expert.comp|-DC_Q5K"
        "mmq_expert_q5k_swiglu|mmq_expert.comp|-DC_Q5K -DSWIGLU"
        "mmq_expert_q5k_swiglu_packed|mmq_expert.comp|-DC_Q5K -DSWIGLU -DPACKED_INPUT"
        "mmq_expert_q6k|mmq_expert.comp|-DC_Q6K"
        "mmq_expert_q6k_swiglu|mmq_expert.comp|-DC_Q6K -DSWIGLU"
        "mmq_expert_q6k_swiglu_packed|mmq_expert.comp|-DC_Q6K -DSWIGLU -DPACKED_INPUT"
        "mmq_expert_q51|mmq_expert.comp|-DC_Q51"
        "mmq_expert_q8|mmq_expert.comp|-DC_Q8"
        "mmq_expert_q8_swiglu|mmq_expert.comp|-DC_Q8 -DSWIGLU"
        "mmq_expert_q8_swiglu_packed|mmq_expert.comp|-DC_Q8 -DSWIGLU -DPACKED_INPUT"
        "q4_quant_x|q4_quant_x.comp|"
        "q4_matmul_dp4a|q4_matmul_dp4a.comp|"
        "q4_matmul_dp4a_swiglu|q4_matmul_dp4a.comp|-DSWIGLU"
        "q4_matmul_wide_dp4a|q4_matmul_dp4a.comp|-DWIDE"
        "q4_expert_q4k_swiglu|q4_matmul.comp|-DC_Q4K -DEXPERT -DSWIGLU"
        "q4_expert_q5k_swiglu|q4_matmul.comp|-DC_Q5K -DEXPERT -DSWIGLU"
        "q4_expert_q6k_swiglu|q4_matmul.comp|-DC_Q6K -DEXPERT -DSWIGLU"
        "q4_expert_q8_swiglu|q4_matmul.comp|-DC_Q8 -DEXPERT -DSWIGLU"
        "q4_expert_q51|q4_matmul.comp|-DC_Q51 -DEXPERT"
        "q4_expert_q8|q4_matmul.comp|-DC_Q8 -DEXPERT"
        "q4_expert_q4k|q4_matmul.comp|-DC_Q4K -DEXPERT"
        "q4_expert_q5k|q4_matmul.comp|-DC_Q5K -DEXPERT"
        "q4_expert_q6k|q4_matmul.comp|-DC_Q6K -DEXPERT"
        "q4_gemm_q8|q4_gemm.comp|-DC_Q8"
        "q4_gemm_q8_swiglu|q4_gemm.comp|-DC_Q8 -DSWIGLU"
        "q4_gemm_f32|q4_gemm.comp|-DC_F32"
        "q4_gemm_f32_swiglu|q4_gemm.comp|-DC_F32 -DSWIGLU"
        "q4_gemm_expert_q4k_swiglu|q4_gemm.comp|-DC_Q4K -DEXPERT -DSWIGLU"
        "q4_gemm_expert_q5k_swiglu|q4_gemm.comp|-DC_Q5K -DEXPERT -DSWIGLU"
        "q4_gemm_expert_q6k_swiglu|q4_gemm.comp|-DC_Q6K -DEXPERT -DSWIGLU"
        "q4_gemm_expert_q8_swiglu|q4_gemm.comp|-DC_Q8 -DEXPERT -DSWIGLU"
        "q4_gemm_expert_q51|q4_gemm.comp|-DC_Q51 -DEXPERT"
        "q4_gemm_expert_q8|q4_gemm.comp|-DC_Q8 -DEXPERT"
        "q4_gemm_expert_q4k|q4_gemm.comp|-DC_Q4K -DEXPERT"
        "q4_gemm_expert_q5k|q4_gemm.comp|-DC_Q5K -DEXPERT"
        "q4_gemm_expert_q6k|q4_gemm.comp|-DC_Q6K -DEXPERT"
        "q4_gemm_q6k|q4_gemm.comp|-DC_Q6K"
        "q4_gemm_coop_q8|q4_gemm_coop.comp|-DC_Q8"
        "dense_coop_direct_gemm|dense_tile_gemm.comp|-DDIRECT_TILES"
        "dense_coop_hc_up_mix|dense_tile_gemm.comp|-DHC_UP_MIX"
        "dense_coop_hc_up_mix_direct|dense_tile_gemm.comp|-DDIRECT_TILES -DHC_UP_MIX"
        "q4_gemm_coop_q8_swiglu|q4_gemm_coop.comp|-DC_Q8 -DSWIGLU"
        "q4_gemm_coop_f32|q4_gemm_coop.comp|-DC_F32"
        "q4_gemm_coop_f32_swiglu|q4_gemm_coop.comp|-DC_F32 -DSWIGLU"
        "q4_gemm_coop_expert_q4k_swiglu|q4_gemm_coop.comp|-DC_Q4K -DEXPERT -DSWIGLU"
        "q4_gemm_coop_expert_q5k_swiglu|q4_gemm_coop.comp|-DC_Q5K -DEXPERT -DSWIGLU"
        "q4_gemm_coop_expert_q6k_swiglu|q4_gemm_coop.comp|-DC_Q6K -DEXPERT -DSWIGLU"
        "q4_gemm_coop_expert_q8_swiglu|q4_gemm_coop.comp|-DC_Q8 -DEXPERT -DSWIGLU"
        "q4_gemm_coop_expert_q51|q4_gemm_coop.comp|-DC_Q51 -DEXPERT"
        "q4_gemm_coop_expert_q8|q4_gemm_coop.comp|-DC_Q8 -DEXPERT"
        "q4_gemm_coop_expert_q4k|q4_gemm_coop.comp|-DC_Q4K -DEXPERT"
        "q4_gemm_coop_expert_q5k|q4_gemm_coop.comp|-DC_Q5K -DEXPERT"
        "q4_gemm_coop_expert_q6k|q4_gemm_coop.comp|-DC_Q6K -DEXPERT"
        "q4_gemm_coop_q6k|q4_gemm_coop.comp|-DC_Q6K"
        "q4_hc_combine_norm|q4_hc.comp|-DHC_COMBINE_NORM"
        "q4_hc_broadcast|q4_hc.comp|-DHC_BROADCAST"
        "q4_hc_norm|q4_hc.comp|-DHC_NORM"
        "q4_hc_mix|q4_hc.comp|-DHC_MIX"
        "q4_hc_combine|q4_hc.comp|-DHC_COMBINE"
        "q4_hc_step|q4_hc.comp|-DHC_STEP"
        "q4_hc_step_pack_i8_kg256|q4_hc.comp|-DHC_STEP -DPACK_I8_KG256"
        "q4_ple_gate|q4_ple.comp|-DPLE_GATE"
        "q4_ple_conv|q4_ple.comp|-DPLE_CONV"
        "gated_norm_sigmoid|gated_norm.comp|-DGATE_SIGMOID"
        "deltanet_tiled|deltanet.comp|-DV_TILED"
        "deltanet_tiled_snap|deltanet.comp|-DV_TILED -DSNAP"
        "conv1d_snap|conv1d.comp|-DSNAP"
        "q4_hc_cat|q4_hc.comp|-DHC_CAT"
        "moe_combine_set|moe_combine.comp|-DASSIGN"
        "q4_moe_combine_hc|q4_moe_combine_hc.comp|"
        "qk_norm_rope_kv16|qk_norm_rope.comp|-DKV16"
        "qk_norm_rope_kv8|qk_norm_rope.comp|-DKV8"
        "attention_kv8|attention.comp|-DKV8"
        "attention_qsa_kv8|attention.comp|-DQSA -DKV8"
        "qk_norm_rope_kv16_paged|qk_norm_rope.comp|-DKV16 -DPAGED_KV"
        "attention_kv16|attention.comp|-DKV16"
        "attention_kv16_paged|attention.comp|-DKV16 -DPAGED_KV"
        "attention_coop_prefill_paged|attention_prefill.comp|-DPAGED_KV"
        "attention_coop_selected_paged|attention_prefill.comp|-DSELECTED -DPAGED_KV"
        "attention_qsa_kv16|attention.comp|-DQSA -DKV16"
        "attention_qsa_kv16_paged|attention.comp|-DQSA -DKV16 -DPAGED_KV")
    foreach(bits 4 8)
        list(APPEND QW_SHADERS
            "qk_norm_rope_kv${bits}_paged|qk_norm_rope.comp|-DKV_BITS=${bits} -DPAGED_KV"
            "attention_kv${bits}_paged|attention.comp|-DKV_BITS=${bits} -DPAGED_KV"
            "attention_qsa_kv${bits}_paged|attention.comp|-DKV_BITS=${bits} -DPAGED_KV -DQSA"
            "kv_expand_${bits}|kv_expand.comp|-DKV_BITS=${bits}")
    endforeach()
    set(spv_files "")
    set(spv_args "")
    file(GLOB shader_deps ${CMAKE_SOURCE_DIR}/shaders/*)
    foreach(s ${QW_SHADERS})
        string(REPLACE "|" ";" parts "${s}")
        list(GET parts 0 name)
        list(GET parts 1 src)
        list(GET parts 2 defs)
        separate_arguments(defs)
        set(out ${CMAKE_BINARY_DIR}/spv/${name}.spv)
        add_custom_command(OUTPUT ${out}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/spv
            COMMAND Vulkan::glslc --target-env=vulkan1.3 -O ${defs} ${CMAKE_SOURCE_DIR}/shaders/${src} -o ${out}
            DEPENDS ${shader_deps} VERBATIM)
        list(APPEND spv_files ${out})
        list(APPEND spv_args "${name}=${out}")
    endforeach()
    list(JOIN spv_args "\n" spv_lines)
    file(WRITE ${CMAKE_BINARY_DIR}/spv_list.txt "${spv_lines}\n")
    add_custom_command(OUTPUT ${CMAKE_BINARY_DIR}/gen/shaders_spv.h
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/gen
        COMMAND ${CMAKE_COMMAND} -DOUT=${CMAKE_BINARY_DIR}/gen/shaders_spv.h -DLIST=${CMAKE_BINARY_DIR}/spv_list.txt -P ${CMAKE_SOURCE_DIR}/cmake/embed_spv.cmake
        DEPENDS ${spv_files} ${CMAKE_BINARY_DIR}/spv_list.txt ${CMAKE_SOURCE_DIR}/cmake/embed_spv.cmake VERBATIM)
    target_sources(qwen PRIVATE src/vk_backend.cpp src/qwen4_vk.cpp src/vram_query.cpp ${CMAKE_BINARY_DIR}/gen/shaders_spv.h)
    target_include_directories(qwen PRIVATE ${CMAKE_BINARY_DIR}/gen)
    target_compile_definitions(qwen PRIVATE QW_VULKAN=1)
    target_link_libraries(qwen PRIVATE Vulkan::Vulkan)

    add_executable(kv_codec_test EXCLUDE_FROM_ALL tests/kv_codec_test.cpp ${CMAKE_BINARY_DIR}/gen/shaders_spv.h)
    target_include_directories(kv_codec_test PRIVATE src ${CMAKE_BINARY_DIR}/gen)
    target_link_libraries(kv_codec_test PRIVATE Vulkan::Vulkan)
endif()

if(QW_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8")
        set(QW_CUDA_ARCHS "86;89;120")
    else()
        set(QW_CUDA_ARCHS "86;89")
    endif()
    set_target_properties(qwen PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        CUDA_ARCHITECTURES "${QW_CUDA_ARCHS}")
    target_sources(qwen PRIVATE src/qwen4_cuda.cu)
    if(NOT QW_VULKAN)
        target_sources(qwen PRIVATE src/vram_query.cpp)
    endif()
    target_compile_definitions(qwen PRIVATE QW_CUDA=1)
    if(MSVC)
        target_compile_options(qwen PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -allow-unsupported-compiler -Xcompiler=/utf-8 -Xcompiler=/bigobj>)
    else()
        target_compile_options(qwen PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)
    endif()
    target_link_libraries(qwen PRIVATE CUDA::cudart CUDA::cublas)
endif()
