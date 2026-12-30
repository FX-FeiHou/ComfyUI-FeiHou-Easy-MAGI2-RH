# ComfyUI-FeiHou-Easy-MAGI2-RH

> **⚠️ 本版本仅支持 [RunningHub](https://www.runninghub.cn) 在线平台。**
> **本地用户请下载 ComfyUI-FeiHou-Easy-MAGI2 节点：https://github.com/FX-FeiHou/ComfyUI-FeiHou-Easy-MAGI2**
>
> **This edition only supports the RunningHub online platform.** To run on your own computer, use ComfyUI-FeiHou-Easy-MAGI2 instead: https://github.com/FX-FeiHou/ComfyUI-FeiHou-Easy-MAGI2

这是 FeiHou Easy MAGI-2 的 RunningHub 版。推理部分和标准版相同，模型加载和素材上传按 RunningHub 的规范重写。

## 和标准版的区别

| 项目 | 标准版 | RH 版 |
| --- | --- | --- |
| 主模型 | 下拉框列出本机文件，支持分片文件夹，自动搭配骨干 | 点开后由平台弹出资源窗口；只能用完整的单个文件 |
| LoRA | 下拉框列出本机文件 | 点开后由平台弹出资源窗口，`none` 等于不加 |
| 声音统计文件 | 放在主模型旁边 | 节点自带，不用管 |
| 分层面板、测硬盘速度 | 有 | 没有：编辑页面和执行的机器不是同一台。实际分层写在运行日志里 |
| 素材 | 本机 `input` 目录 | 走平台上传；执行时由平台同步到机器上 |
| 外接素材 | 接 Easy H3 的素材节点 | 加载图像、视频、音频直接接到媒体节点左边 |
| 示例工作流的保存节点 | Video Combine V2 | VHS_VideoCombine |

## 模型

以下文件在 RunningHub 上都已经有（2026-12-30 查看），示例工作流里已经选好：

| 项目 | 文件 |
| --- | --- |
| 模型（推荐，约 275 GB） | `magi2_w4a8_convrot.safetensors` |
| 模型（精度更高、更慢，约 486 GB） | `magi2_int8_convrot.safetensors` |
| 文字编码器 | `qwen3.5_27b_nvfp4_awq.safetensors` |
| 视频 VAE | `wan2.2_vae.safetensors` |
| 音频 VAE | `magi2_ear_vae_44k.safetensors` |
| LoRA（可不加） | 资源窗口里搜索 `magi2` |

模型放不进显存和内存的部分，每一步都要从平台的模型盘读，速度取决于机型和盘，请选显存最大的机型。

## 节点

- **加载器（三级内存）**：选模型，自动把 40 层分到显存、内存和硬盘。
- **LoRA**：接在加载器和生成之间，要叠加几个就串几个。加速 LoRA 要同时改 `BasicScheduler` 的步数；推荐 `magi2_dmd2_v3`（g0042），强度 1，6 步，不要用 4 步。
- **媒体**：9 张图片、3 段视频、3 段音频，点击或拖入上传，拖动调换位置，视频和音频可以截取。
- **接入其他节点的素材**：接到「媒体」节点每类素材左边的接口，接上一个会再出现下一个，和上传的卡片一起用。编号固定，拔掉一根不影响其他的。视频可以接 `VIDEO`，也可以接 `IMAGE` 帧序列（按 24 帧/秒），帧序列可以另外接声音。
- **生成**、**输出**：和标准版一样。提示词里输入 `@` 选择素材，选好后显示成带缩略图的标签，鼠标停上去看大图。

- **帧率**：12.5、15、16、20、24、25、30。官方只提供 12.5 和 25，其他帧率效果没有官方保证。
- **二采放大**：给「二次采样」工作流用。第一遍用小尺寸定下动作、构图和声音，放大后第二遍补细节（用加速 LoRA 时 3 步，不用时 5 步，`denoise` 0.3）。生成节点的分辨率是第一遍的尺寸，成片尺寸由放大倍数决定，声音不改动。

### 发布成 AI 应用

在工作流里，素材直接传到媒体节点的卡片上就行。发布成 AI 应用时，平台的「选择节点参数」里只有加载图像、加载视频、加载音频和 Primitive 这类节点，没有自定义节点的卡片（2026-12-30 用 Easy H3 的应用核对过）。要让应用的用户上传素材，把加载图像、加载视频、加载音频接到媒体节点左边；提示词等参数同理，用 Primitive 节点接入。

## 开发时要守的规矩

- 不遍历模型目录，不列出 UNET 和 LoRA；主模型和 LoRA 的输入是空下拉框加 `rh_resource_model_picker`，运行时用 `folder_paths.get_full_path_or_raise` 取路径。
- 素材先 `exists_annotated_filepath` 再 `get_annotated_filepath`，不自己拼 `input` 目录；`IS_CHANGED` 里不触发下载。
- 前端扩展要在 `rh.nodes` 里登记全部节点；新增节点时一起加。
- 不改节点类名、接口顺序和控件顺序，已发布的工作流靠它们对应。

测试（用 ComfyUI 的 Python，不需要模型）：

```
python tests/test_easy_magi2_rh.py
```

文件夹不在 `custom_nodes` 里时，先把环境变量 `COMFYUI_PATH` 设成 ComfyUI 的位置。

## 许可证

本节点包为 GPL-3.0。`magi2_stats` 里的声音统计文件（64 个均值和 64 个标准差，未修改）来自 `sand-ai/MAGI-2`，适用同目录的 MAGI Model Community License。MAGI-2 的权重、上述文件和生成结果仅限非商业用途，商用需要 Sand AI 书面授权。
