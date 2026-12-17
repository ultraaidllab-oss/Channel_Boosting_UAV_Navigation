from typing import Tuple, Optional, Union

from mlagents.trainers.torch_entities.layers import linear_layer, Initialization, Swish

from mlagents.torch_utils import torch, nn
from mlagents.trainers.torch_entities.model_serialization import exporting_to_onnx


class Normalizer(nn.Module):
    def __init__(self, vec_obs_size: int):
        super().__init__()
        self.register_buffer("normalization_steps", torch.tensor(1))
        self.register_buffer("running_mean", torch.zeros(vec_obs_size))
        self.register_buffer("running_variance", torch.ones(vec_obs_size))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        normalized_state = torch.clamp(
            (inputs - self.running_mean)
            / torch.sqrt(self.running_variance / self.normalization_steps),
            -5,
            5,
        )
        return normalized_state

    def update(self, vector_input: torch.Tensor) -> None:
        with torch.no_grad():
            steps_increment = vector_input.size()[0]
            total_new_steps = self.normalization_steps + steps_increment

            input_to_old_mean = vector_input - self.running_mean
            new_mean: torch.Tensor = self.running_mean + (
                input_to_old_mean / total_new_steps
            ).sum(0)

            input_to_new_mean = vector_input - new_mean
            new_variance = self.running_variance + (
                input_to_new_mean * input_to_old_mean
            ).sum(0)
            # Update references. This is much faster than in-place data update.
            self.running_mean: torch.Tensor = new_mean
            self.running_variance: torch.Tensor = new_variance
            self.normalization_steps: torch.Tensor = total_new_steps

    def copy_from(self, other_normalizer: "Normalizer") -> None:
        self.normalization_steps.data.copy_(other_normalizer.normalization_steps.data)
        self.running_mean.data.copy_(other_normalizer.running_mean.data)
        self.running_variance.copy_(other_normalizer.running_variance.data)


def conv_output_shape(
    h_w: Tuple[int, int],
    kernel_size: Union[int, Tuple[int, int]] = 1,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
) -> Tuple[int, int]:
    """
    Calculates the output shape (height and width) of the output of a convolution layer.
    kernel_size, stride, padding and dilation correspond to the inputs of the
    torch.nn.Conv2d layer (https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html)
    :param h_w: The height and width of the input.
    :param kernel_size: The size of the kernel of the convolution (can be an int or a
    tuple [width, height])
    :param stride: The stride of the convolution
    :param padding: The padding of the convolution
    :param dilation: The dilation of the convolution
    """
    from math import floor

    if not isinstance(kernel_size, tuple):
        kernel_size = (int(kernel_size), int(kernel_size))
    h = floor(
        ((h_w[0] + (2 * padding) - (dilation * (kernel_size[0] - 1)) - 1) / stride) + 1
    )
    w = floor(
        ((h_w[1] + (2 * padding) - (dilation * (kernel_size[1] - 1)) - 1) / stride) + 1
    )
    return h, w


def pool_out_shape(h_w: Tuple[int, int], kernel_size: int) -> Tuple[int, int]:
    """
    Calculates the output shape (height and width) of the output of a max pooling layer.
    kernel_size corresponds to the inputs of the
    torch.nn.MaxPool2d layer (https://pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html)
    :param kernel_size: The size of the kernel of the convolution
    """
    height = (h_w[0] - kernel_size) // 2 + 1
    width = (h_w[1] - kernel_size) // 2 + 1
    return height, width


class VectorInput(nn.Module):
    CB_FRAME_SIZE = 325
    CB_SUPPORTED_FRAME_SIZES = (282, 325)
    CB_CARRIER_SLOTS = 3
    CB_GLOBAL_STATE_SLOTS = 16
    ENABLE_SENSOR_CB = True  # False = pure flat VectorInput baseline; True = Dynamic Sensor-Side Channel Boosting (LiDAR, IMU, GPS, DWV)

    # Exact per-frame sensor slices inside the 282-dim PIEAS_UAV_LEARNER observation vector:
    #   LiDAR (54): [141:168] (27 3D obstacle rays+force) + [232:259] (3 agg + 24 360-deg rays)
    #   IMU   (30): [0:12] (12 core kinematics) + [168:186] (18 IMU accel/gyro/attitude)
    #   GPS   (32): [186:202] (8 own GPS + 8 bearing) + [212:228] (16 target GPS/vel/pred)
    #   DWV   (62): [12:47] (35 targets/one-hot/load/nav) + [202:212] (10 local target/alt)
    #               + [228:232] (4 hold state) + [266:279] (13 target selection)
    CB_SENSOR_SLICES_282 = {
        "lidar": ((141, 168), (232, 259)),
        "imu": ((0, 12), (168, 186)),
        "gps": ((186, 202), (212, 228)),
        "dwv": ((12, 47), (202, 212), (228, 232), (266, 279)),
    }
    CB_SENSOR_ORDER = ("lidar", "imu", "gps", "dwv")

    def __init__(self, input_size: int, normalize: bool = False):
        super().__init__()
        self.input_size = input_size
        self.normalizer: Optional[Normalizer] = None
        if normalize:
            self.normalizer = Normalizer(input_size)

        self.active_frame_size: Optional[int] = None
        for fsize in self.CB_SUPPORTED_FRAME_SIZES:
            if input_size >= fsize and input_size % fsize == 0:
                self.active_frame_size = fsize
                break

        # Mask out the 3 bridged CB-MARL reward carrier slots at the tail of each frame
        # ([279:282] for 282-dim curriculum.unity frames, or [322:325] for 325-dim frames)
        # so raw reward numbers never leak into Actor/Critic observations or ONNX exports.
        if self.active_frame_size is not None:
            mask = torch.ones(input_size, dtype=torch.float32)
            num_stacks = input_size // self.active_frame_size
            for k in range(1, num_stacks + 1):
                end_idx = k * self.active_frame_size
                mask[end_idx - self.CB_CARRIER_SLOTS : end_idx] = 0.0
            self.register_buffer("cb_carrier_mask", mask)
        else:
            self.cb_carrier_mask = None

        # Sensor-Side Channel Boosting v2 (SCB-v2):
        #   1) 2-layer per-sensor modality encoders (captures temporal motion across 4 stacked frames)
        #   2) 16-dim Frozen Orthogonal Sensor Anchor (prevents early gate drift / lock-in)
        #   3) Bounded competitive softmax gate: alpha = 0.60 + 1.60 * softmax(logits) (floor=0.60, sum=4.0)
        #   4) Zero-initialized cross-sensor residual feature boost projection (true Channel Boosting)
        self.use_sensor_cb = (
            self.ENABLE_SENSOR_CB and self.active_frame_size == 282
        )
        self.last_sensor_weights: Optional[torch.Tensor] = None
        if self.use_sensor_cb:
            num_stacks = input_size // 282
            sensor_mask = torch.zeros(4, input_size, dtype=torch.float32)
            self._sensor_stacked_slices = {}
            enc_dim = 32
            self.cb_sensor_encoders = nn.ModuleDict()
            for ch_idx, ch_name in enumerate(self.CB_SENSOR_ORDER):
                slices = []
                ch_total_dim = 0
                for s_idx in range(num_stacks):
                    offset = s_idx * 282
                    for a, b in self.CB_SENSOR_SLICES_282[ch_name]:
                        slices.append((offset + a, offset + b))
                        sensor_mask[ch_idx, offset + a : offset + b] = 1.0
                        ch_total_dim += b - a
                self._sensor_stacked_slices[ch_name] = tuple(slices)
                self.cb_sensor_encoders[ch_name] = nn.Sequential(
                    nn.Linear(ch_total_dim, 64),
                    Swish(),
                    nn.Linear(64, enc_dim),
                    Swish(),
                )
            other_mask = (1.0 - sensor_mask.sum(dim=0, keepdim=True)).clamp(min=0.0)
            self.register_buffer("cb_sensor_mask", sensor_mask)
            self.register_buffer("cb_other_mask", other_mask)

            # Frozen Orthogonal Sensor Anchor (16-dim stationary geometric reference)
            aux_dim = 16
            s_aux1 = nn.Linear(input_size, 32)
            s_aux2 = nn.Linear(32, aux_dim)
            nn.init.orthogonal_(s_aux1.weight, gain=1.0)
            nn.init.zeros_(s_aux1.bias)
            nn.init.orthogonal_(s_aux2.weight, gain=1.0)
            nn.init.zeros_(s_aux2.bias)
            self.cb_sensor_aux = nn.Sequential(
                s_aux1,
                Swish(),
                s_aux2,
                nn.Tanh(),
            )
            for p in self.cb_sensor_aux.parameters():
                p.requires_grad = False

            # Competitive Softmax Gate with 0.60 floor (prevents IMU/DWV starvation)
            gate_out = nn.Linear(32, 4)
            nn.init.normal_(gate_out.weight, mean=0.0, std=0.01)
            nn.init.zeros_(gate_out.bias)  # 0.60 + 1.60 * softmax(0) = [1, 1, 1, 1]
            self.cb_sensor_gate = nn.Sequential(
                nn.Linear(enc_dim * 4 + aux_dim, 32),
                Swish(),
                gate_out,
            )

            # Cross-sensor residual feature boost projection (zero-init for smooth identity start)
            boost_out = nn.Linear(64, input_size)
            nn.init.zeros_(boost_out.weight)
            nn.init.zeros_(boost_out.bias)
            self.cb_sensor_boost_proj = nn.Sequential(
                nn.Linear(enc_dim * 4, 64),
                Swish(),
                boost_out,
            )

    def enable_decentralized_actor_mask(self) -> None:
        """
        Step 4 Asymmetric CTDE:
        - For 325-dim frames (CB_UAV_Learner): Masks out both the 16 Centralized Global Swarm State
          slots [306:322] AND the 3 reward carrier slots [322:325].
        - For 282-dim frames (PIEAS_UAV_LEARNER): Masks out the 3 reward carrier slots [279:282],
          preserving the agent's local target-selection features [266:279].
        """
        if self.cb_carrier_mask is not None and self.active_frame_size is not None:
            num_stacks = self.input_size // self.active_frame_size
            if self.active_frame_size == 325:
                total_masked = self.CB_GLOBAL_STATE_SLOTS + self.CB_CARRIER_SLOTS
            else:
                total_masked = self.CB_CARRIER_SLOTS
            with torch.no_grad():
                for k in range(1, num_stacks + 1):
                    end_idx = k * self.active_frame_size
                    self.cb_carrier_mask[end_idx - total_masked : end_idx] = 0.0

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.cb_carrier_mask is not None:
            inputs = inputs * self.cb_carrier_mask
        if self.normalizer is not None:
            inputs = self.normalizer(inputs)
            if self.cb_carrier_mask is not None:
                inputs = inputs * self.cb_carrier_mask
        if self.use_sensor_cb:
            ch_embeds = []
            for ch_name in self.CB_SENSOR_ORDER:
                parts = [inputs[:, a:b] for (a, b) in self._sensor_stacked_slices[ch_name]]
                ch_vec = torch.cat(parts, dim=-1)
                ch_embeds.append(self.cb_sensor_encoders[ch_name](ch_vec))
            fused_sensors = torch.cat(ch_embeds, dim=-1)
            with torch.no_grad():
                sensor_aux = self.cb_sensor_aux(inputs)
            gate_in = torch.cat([fused_sensors, sensor_aux], dim=-1)
            alpha = 0.60 + 1.60 * torch.softmax(self.cb_sensor_gate(gate_in), dim=-1)
            if not exporting_to_onnx.is_exporting():
                self.last_sensor_weights = alpha.detach().mean(dim=0)
            feature_weights = torch.matmul(alpha, self.cb_sensor_mask) + self.cb_other_mask
            boost_residual = self.cb_sensor_boost_proj(fused_sensors)
            inputs = inputs * feature_weights + boost_residual
            if self.cb_carrier_mask is not None:
                inputs = inputs * self.cb_carrier_mask
        return inputs

    def copy_normalization(self, other_input: "VectorInput") -> None:
        if self.normalizer is not None and other_input.normalizer is not None:
            self.normalizer.copy_from(other_input.normalizer)

    def update_normalization(self, inputs: torch.Tensor) -> None:
        if self.normalizer is not None:
            if self.cb_carrier_mask is not None:
                inputs = inputs * self.cb_carrier_mask.to(inputs.device)
            self.normalizer.update(inputs)


class FullyConnectedVisualEncoder(nn.Module):
    def __init__(
        self, height: int, width: int, initial_channels: int, output_size: int
    ):
        super().__init__()
        self.output_size = output_size
        self.input_size = height * width * initial_channels
        self.dense = nn.Sequential(
            linear_layer(
                self.input_size,
                self.output_size,
                kernel_init=Initialization.KaimingHeNormal,
                kernel_gain=1.41,  # Use ReLU gain
            ),
            nn.LeakyReLU(),
        )

    def forward(self, visual_obs: torch.Tensor) -> torch.Tensor:
        if not exporting_to_onnx.is_exporting():
            visual_obs = visual_obs.permute([0, 3, 1, 2])
        hidden = visual_obs.reshape(-1, self.input_size)
        return self.dense(hidden)


class SmallVisualEncoder(nn.Module):
    """
    CNN architecture used by King in their Candy Crush predictor
    https://www.researchgate.net/publication/328307928_Human-Like_Playtesting_with_Deep_Learning
    """

    def __init__(
        self, height: int, width: int, initial_channels: int, output_size: int
    ):
        super().__init__()
        self.h_size = output_size
        conv_1_hw = conv_output_shape((height, width), 3, 1)
        conv_2_hw = conv_output_shape(conv_1_hw, 3, 1)
        self.final_flat = conv_2_hw[0] * conv_2_hw[1] * 144

        self.conv_layers = nn.Sequential(
            nn.Conv2d(initial_channels, 35, [3, 3], [1, 1]),
            nn.LeakyReLU(),
            nn.Conv2d(35, 144, [3, 3], [1, 1]),
            nn.LeakyReLU(),
        )
        self.dense = nn.Sequential(
            linear_layer(
                self.final_flat,
                self.h_size,
                kernel_init=Initialization.KaimingHeNormal,
                kernel_gain=1.41,  # Use ReLU gain
            ),
            nn.LeakyReLU(),
        )

    def forward(self, visual_obs: torch.Tensor) -> torch.Tensor:
        if not exporting_to_onnx.is_exporting():
            visual_obs = visual_obs.permute([0, 3, 1, 2])
        hidden = self.conv_layers(visual_obs)
        hidden = hidden.reshape(-1, self.final_flat)
        return self.dense(hidden)


class SimpleVisualEncoder(nn.Module):
    def __init__(
        self, height: int, width: int, initial_channels: int, output_size: int
    ):
        super().__init__()
        self.h_size = output_size
        conv_1_hw = conv_output_shape((height, width), 8, 4)
        conv_2_hw = conv_output_shape(conv_1_hw, 4, 2)
        self.final_flat = conv_2_hw[0] * conv_2_hw[1] * 32

        self.conv_layers = nn.Sequential(
            nn.Conv2d(initial_channels, 16, [8, 8], [4, 4]),
            nn.LeakyReLU(),
            nn.Conv2d(16, 32, [4, 4], [2, 2]),
            nn.LeakyReLU(),
        )
        self.dense = nn.Sequential(
            linear_layer(
                self.final_flat,
                self.h_size,
                kernel_init=Initialization.KaimingHeNormal,
                kernel_gain=1.41,  # Use ReLU gain
            ),
            nn.LeakyReLU(),
        )

    def forward(self, visual_obs: torch.Tensor) -> torch.Tensor:
        if not exporting_to_onnx.is_exporting():
            visual_obs = visual_obs.permute([0, 3, 1, 2])
        hidden = self.conv_layers(visual_obs)
        hidden = hidden.reshape(-1, self.final_flat)
        return self.dense(hidden)


class NatureVisualEncoder(nn.Module):
    def __init__(
        self, height: int, width: int, initial_channels: int, output_size: int
    ):
        super().__init__()
        self.h_size = output_size
        conv_1_hw = conv_output_shape((height, width), 8, 4)
        conv_2_hw = conv_output_shape(conv_1_hw, 4, 2)
        conv_3_hw = conv_output_shape(conv_2_hw, 3, 1)
        self.final_flat = conv_3_hw[0] * conv_3_hw[1] * 64

        self.conv_layers = nn.Sequential(
            nn.Conv2d(initial_channels, 32, [8, 8], [4, 4]),
            nn.LeakyReLU(),
            nn.Conv2d(32, 64, [4, 4], [2, 2]),
            nn.LeakyReLU(),
            nn.Conv2d(64, 64, [3, 3], [1, 1]),
            nn.LeakyReLU(),
        )
        self.dense = nn.Sequential(
            linear_layer(
                self.final_flat,
                self.h_size,
                kernel_init=Initialization.KaimingHeNormal,
                kernel_gain=1.41,  # Use ReLU gain
            ),
            nn.LeakyReLU(),
        )

    def forward(self, visual_obs: torch.Tensor) -> torch.Tensor:
        if not exporting_to_onnx.is_exporting():
            visual_obs = visual_obs.permute([0, 3, 1, 2])
        hidden = self.conv_layers(visual_obs)
        hidden = hidden.reshape([-1, self.final_flat])
        return self.dense(hidden)


class ResNetBlock(nn.Module):
    def __init__(self, channel: int):
        """
        Creates a ResNet Block.
        :param channel: The number of channels in the input (and output) tensors of the
        convolutions
        """
        super().__init__()
        self.layers = nn.Sequential(
            Swish(),
            nn.Conv2d(channel, channel, [3, 3], [1, 1], padding=1),
            Swish(),
            nn.Conv2d(channel, channel, [3, 3], [1, 1], padding=1),
        )

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        return input_tensor + self.layers(input_tensor)


class ResNetVisualEncoder(nn.Module):
    def __init__(
        self, height: int, width: int, initial_channels: int, output_size: int
    ):
        super().__init__()
        n_channels = [16, 32, 32]  # channel for each stack
        n_blocks = 2  # number of residual blocks
        layers = []
        last_channel = initial_channels
        for _, channel in enumerate(n_channels):
            layers.append(nn.Conv2d(last_channel, channel, [3, 3], [1, 1], padding=1))
            layers.append(nn.MaxPool2d([3, 3], [2, 2]))
            height, width = pool_out_shape((height, width), 3)
            for _ in range(n_blocks):
                layers.append(ResNetBlock(channel))
            last_channel = channel
        layers.append(Swish())
        self.final_flat_size = n_channels[-1] * height * width
        self.dense = linear_layer(
            self.final_flat_size,
            output_size,
            kernel_init=Initialization.KaimingHeNormal,
            kernel_gain=1.41,  # Use ReLU gain
        )
        self.sequential = nn.Sequential(*layers)

    def forward(self, visual_obs: torch.Tensor) -> torch.Tensor:
        if not exporting_to_onnx.is_exporting():
            visual_obs = visual_obs.permute([0, 3, 1, 2])
        hidden = self.sequential(visual_obs)
        before_out = hidden.reshape(-1, self.final_flat_size)
        return torch.relu(self.dense(before_out))
