// Fused small steps of the gated delta net (GDN) layers for gfx906: see gdn-fuse.cu.
#pragma once

#include "common.cuh"

// Tries to run the nodes starting at node_idx as one kernel. Returns the number of following nodes to skip,
// 0 if nothing was done, or -1 if this node alone is done (it is part of a fused group that runs at another node).
int ggml_cuda_gdn_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int node_idx);

// True for a Q8_0 weight that the fused gate reads in the canonical layout (the repack leaves it alone).
bool ggml_cuda_gdn_keeps_canonical(const ggml_tensor * w);
