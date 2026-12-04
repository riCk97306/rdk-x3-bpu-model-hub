#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "hb_dnn.h"
#include "hb_sys.h"

#define HB_CHECK(call)                                                               \
  do {                                                                               \
    int32_t _rc = (call);                                                            \
    if (_rc != 0) {                                                                  \
      throw std::runtime_error(std::string(#call) + " failed with code " +           \
                               std::to_string(_rc));                                 \
    }                                                                                \
  } while (0)

struct BpuModelSlot {
  hbPackedDNNHandle_t packed_handle = nullptr;
  hbDNNHandle_t dnn_handle = nullptr;
  hbDNNTensor input{};
  hbDNNTensor output{};
  int32_t in_bytes = 0;
  int32_t out_bytes = 0;

  void load(const std::string &bin_path) {
    const char *files[1] = {bin_path.c_str()};
    HB_CHECK(hbDNNInitializeFromFiles(&packed_handle, files, 1));

    const char **model_names = nullptr;
    int32_t model_cnt = 0;
    HB_CHECK(hbDNNGetModelNameList(&model_names, &model_cnt, packed_handle));
    if (model_cnt < 1) {
      throw std::runtime_error("No model in " + bin_path);
    }
    HB_CHECK(hbDNNGetModelHandle(&dnn_handle, packed_handle, model_names[0]));

    int32_t in_cnt = 0, out_cnt = 0;
    HB_CHECK(hbDNNGetInputCount(&in_cnt, dnn_handle));
    HB_CHECK(hbDNNGetOutputCount(&out_cnt, dnn_handle));
    if (in_cnt != 1 || out_cnt != 1) {
      throw std::runtime_error("Expected 1 input & 1 output in " + bin_path);
    }

    HB_CHECK(hbDNNGetInputTensorProperties(&input.properties, dnn_handle, 0));
    HB_CHECK(hbDNNGetOutputTensorProperties(&output.properties, dnn_handle, 0));

    in_bytes = input.properties.alignedByteSize;
    out_bytes = output.properties.alignedByteSize;
    HB_CHECK(hbSysAllocCachedMem(&input.sysMem[0], in_bytes));
    HB_CHECK(hbSysAllocCachedMem(&output.sysMem[0], out_bytes));
  }

  float *in_ptr() { return reinterpret_cast<float *>(input.sysMem[0].virAddr); }
  const float *out_ptr() const { return reinterpret_cast<const float *>(output.sysMem[0].virAddr); }

  void infer() {
    HB_CHECK(hbSysFlushMem(&input.sysMem[0], HB_SYS_MEM_CACHE_CLEAN));
    hbDNNTaskHandle_t task = nullptr;
    hbDNNTensor *out_ptr_arr = &output;
    hbDNNInferCtrlParam ctrl;
    HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&ctrl);
    HB_CHECK(hbDNNInfer(&task, &out_ptr_arr, &input, dnn_handle, &ctrl));
    HB_CHECK(hbDNNWaitTaskDone(task, 0));
    HB_CHECK(hbDNNReleaseTask(task));
    HB_CHECK(hbSysFlushMem(&output.sysMem[0], HB_SYS_MEM_CACHE_INVALIDATE));
  }

  void release() {
    if (input.sysMem[0].virAddr) {
      hbSysFreeMem(&input.sysMem[0]);
      input.sysMem[0].virAddr = nullptr;
    }
    if (output.sysMem[0].virAddr) {
      hbSysFreeMem(&output.sysMem[0]);
      output.sysMem[0].virAddr = nullptr;
    }
    if (packed_handle) {
      hbDNNRelease(packed_handle);
      packed_handle = nullptr;
    }
  }

  ~BpuModelSlot() { release(); }
};

