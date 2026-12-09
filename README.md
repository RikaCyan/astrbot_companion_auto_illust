# astrbot_companion_auto_illust · 陪伴单轮场景自动配图

一个专为 **「我会永远陪着你 V2」**（`astrbot_plugin_private_companion`）设计的轻量 AstrBot 插件：让大模型在普通聊天中自主判断当前语境是否具有画面感，并通过**单轮隐藏标签**直连 `astrbot_plugin_nai_image` 自动补发场景插图。

**仅适合在主对话模型为指令遵循性高且成本大于生图模型的重型模型时使用！**

**群聊自动配图未测试！**
## 核心特点

1. **仅需 1 次主对话 LLM**：不走多轮工具调用（Tool Call）往返，不额外烧第 2 次主模型上下文。
2. **先发文字、异步补图、失败静默跳过**：默认在发出聊天正文后，后台异步调用 NAI 出图并补发；如果生图超时、被拦截或未配置好，直接静默跳过，绝不打断或污染聊天体验。
3. **不破坏 Prompt 缓存与记忆库**：注入的协议文本完全静态常量，不含动态时间戳；回复返回后第一时间从正文、消息链和运行上下文中彻底剥离 `<auto_illust>` 标签，成功发图后在会话历史写入 `[已生成配图并发送]` 标记。
4. **深度复用陪伴插件生图体系**：
   - **精简协议零重复**：仅当本轮已挂载 `companion_v2_image_generate` 工具声明时注入超精简协议，提示词语法、英文标签/NAI 权重规范、角色外貌取用与负面排除规则全部直接复用该工具声明，零重复开销；本轮已调用正规生图/改图工具时自动让路。
   - **同步角色固定词注入方式**：自动读取陪伴插件的 `fixed_prompt_mode`：
     - `prepend`（前置拼接）：根据自拍/常规与 `apply_fixed_prompt_only_for_character` 设置自动在提示词开头拼接角色固定词（多角色分区时跳过）；
     - `guide`（工具引导）：不在后台硬性前置拼接，直接配合工具声明中的引导让模型按镜头视角按需取用，不作额外重复动作。
   - **同步负面提示词策略**：完整对齐陪伴插件的 `negative_mode`（`safe_default` / `merge` / `replace`）与 `negative_prompt`，通过 `astrbot_plugin_nai_image` 的直连扩展接口（支持多角色坐标分槽与 `character_source="companion"`）出图。

## 安装与前置依赖

- AstrBot `>= 4.27.2`
- **必需**：已安装并启用 [`astrbot_plugin_private_companion`](https://github.com/menglimi/astrbot_plugin_private_companion)（且当前角色/会话开启了生图功能）
- **必需**：已安装并启用 [`astrbot_plugin_nai_image`](https://github.com/woakato/astrbot_plugin_nai_image)

将本目录放入 AstrBot 的 `data/plugins/astrbot_companion_auto_illust` 后重载插件即可。

## 常用指令

- `/自动配图 状态`：查看当前会话生效状态、冷却、今日用量、陪伴插件与 NAI 就绪状态及累计统计
- `/自动配图 开启`：为当前会话强制开启自动配图
- `/自动配图 关闭`：为当前会话强制关闭自动配图
- `/自动配图 默认`：恢复跟随全局私聊/群聊开关
- `/自动配图 重置冷却`：清空当前会话的轮次与时间冷却

## 配置说明（WebUI 插件配置）

- `enabled`：总开关
- `private_enabled` / `group_enabled`：私聊 / 群聊默认开关（群聊默认关闭）
- `delivery_mode`：`async_followup`（先发文字后台补图，推荐）或 `attach_inline`（同条附带）
- `probability`：触发概率门控（`0.0` ~ `1.0`）
- `cooldown_turns` / `cooldown_seconds` / `daily_limit`：同会话间隔轮数、冷却秒数与每日上限
- `default_ratio`：默认画面比例（留空跟随 NAI 插件默认）
- `enable_multi_char`：当 NAI 插件支持时允许 `<char x="..." y="...">` 多角色分区语法
- `custom_scene_guidance`：附加静态配图时机偏好
- `admin_only_commands` / `debug`：指令权限与调试日志
