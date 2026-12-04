// Access to the command buffer of an MLX GPU stream (by index), through exported MLX API only.
#include <mlx/backend/metal/device.h>
#include <mlx/stream.h>

namespace mx = mlx::core;

extern "C" void *dmlx_mlx_gpu_command_buffer(int index) {
    auto &encoder = mx::metal::get_command_encoder(mx::Stream(index, mx::Device::gpu));
    encoder.end_encoding();
    return encoder.get_command_buffer();
}

extern "C" void dmlx_mlx_gpu_commit(int index) {
    auto &encoder = mx::metal::get_command_encoder(mx::Stream(index, mx::Device::gpu));
    encoder.end_encoding();
    encoder.commit();
}
