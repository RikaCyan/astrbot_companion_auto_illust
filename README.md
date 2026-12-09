# astrbot_plugin_auto_illust · 单轮场景自动配图

一个轻量的 AstrBot 插件：让大模型在普通聊天中自主判断当前语境是否具有画面感，并通过**单轮隐藏标签**直连 `astrbot_plugin_nai_image` 自动补发场景插图。

**仅适合在主对话模型为指令遵循性高且成本大于生图模型的重型模型时使用！**

## 核心特点

1. **仅需 1 次主对话 LLM**：不走多轮工具调用（Tool Call）往返，不额外烧第 2 次主模型上下文。
2. **先发文字、异步补图、失败静默跳过**：默认在发出聊天正文后，后台异步调用 NAI 出图并补发；如果生图超时、被拦截或未配置好，直接静默跳过，绝不打断或污染聊天体验。
3. **不破坏 Prompt 缓存与记忆库**：注入的协议文本完全静态常量，不含动态时间戳；回复返回后第一时间从正文、消息链和运行上下文中彻底剥离 `<auto_illust>` 标签。
4. **直连 NAI + 可选联动「我会永远陪着你」**：
   - 直接复用 `astrbot_plugin_nai_image` 的直连扩展接口（支持 `negative_mode`、NovelAI Diffusion V5 原生权重语法及多角色坐标分槽）。
   - 若同时安装了 `astrbot_plugin_private_companion`，可自动读取当前绑定角色固定外观词、注入方式（`prepend` / `guide`）与负面策略，并在本轮已调用正规生图工具时自动让路。
   - **智能协议去重**：检测到本轮已挂载 `companion_v2_image_generate` 工具声明时，自动切换为超精简协议，提示词规范、V5 语法与角色外貌直接引用已有工具声明，零重复开销；未挂载时则自动使用独立完整协议，确保单独安装也能开箱即用。

## 安装与前置依赖

- AstrBot `>= 4.27.2`
- 已安装并启用 [`astrbot_plugin_nai_image`](https://github.com/woakato/astrbot_plugin_nai_image)
- （可选）配合 [`astrbot_plugin_private_companion`](https://github.com/menglimi/astrbot_plugin_private_companion) 使用可自动联动角色固定词与负面词策略

将本目录放入 AstrBot 的 `data/plugins/astrbot_plugin_auto_illust` 后重载插件即可。

## 常用指令

- `/自动配图 状态`：查看当前会话生效状态、冷却、今日用量、NAI 联动与累计统计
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
- `sync_companion_settings`：是否联动「我会永远陪着你」的角色固定词与负面策略
- `character_fixed_prompt` / `negative_prompt` / `negative_mode` / `fixed_prompt_mode`：独立使用时或未联动陪伴插件时的兜底配置
