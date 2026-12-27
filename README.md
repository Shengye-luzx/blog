# 路智翔的博客（Hux Blog 主题）

路智翔（Luzx）的个人博客，基于 Jekyll + Hux Blog 主题，托管在 GitHub Pages：

- **博客**：<https://shengye-luzx.github.io/blog/>
- **仓库**：<https://github.com/Shengye-luzx/blog>

主题来自开源的 [Hux Blog](https://github.com/Huxpro/huxpro.github.io)（[Apache-2.0](https://github.com/Shengye-luzx/blog/blob/main/LICENSE) 协议），在其基础上做了清理与适配（去掉原作者的个人内容、统计/评论/广告配置，部署到 `/blog/` 子路径）。文章与站点配置均为自己的内容。

## 主题定制说明

在原主题基础上做的调整：

- **头图统一为 2560×580（4.4:1）横幅**：HOME 用 `img/home-bg.jpg`，ABOUT 用 `img/about-bg.jpg`，ARCHIVE 用 `img/archive-bg.jpg`，文章页默认用 `img/post-bg.jpg`（`_includes/intro-header.html` 中处理）
- **头部样式统一**：HOME / ABOUT / ARCHIVE / 文章页头部固定 440px 高，背景底部对齐，默认 40% 暗色遮罩（页面 front matter 可用 `header-mask` 覆盖）
- **标语样式**：页面标语字号 26px、与标题间距 24px
- 覆盖样式集中在 `css/hux-blog.css` 和 `css/hux-blog.min.css` 文件末尾的「自定义覆盖」段落

## 目录结构

```
.
├── _config.yml              # ⭐ 站点配置：标题、描述、头像、社交链接、分页、友链……
├── _posts/                  # ⭐ 文章：一个 Markdown 文件一篇（YYYY-MM-DD-标题.md）
├── _includes/               # 页面片段（导航、页脚、侧边栏、头图模板 intro-header.html…）
│   └── about/zh.md, en.md   # 关于页正文（中 / 英）
├── _layouts/                # 页面模板（default / page / post / keynote）
├── about.html               # /about/ 关于页
├── archive.html             # /archive/ 归档 + 标签筛选页
├── index.html               # 首页文章列表
├── search.json              # 站内搜索用的数据
├── img/                     # 头像、favicon、各页面头图（*-bg.jpg）
├── css/ js/ fonts/          # 主题静态资源
├── scripts/new-post.mjs     # 新建文章的小脚本
└── LICENSE                  # Apache-2.0（Hux Blog 原协议，需保留）
```

## 写一篇文章

一条命令生成带模板的 Markdown（不需要安装依赖，有 Node 就行）：

```bash
node scripts/new-post.mjs "GRPO 学习笔记" --tags "LLM,强化学习" --subtitle "一句话副标题"
# 也可以自己指定文件名： --slug grpo-notes
```

会创建 `_posts/YYYY-MM-DD-grpo-notes.md`。也可以直接手动新建，开头写：

```yaml
---
layout: post
title: "GRPO 学习笔记"
subtitle: "显示在标题下方的一句话副标题"
date: 2026-12-22 10:00:00
author: "路智翔"
header-img: "img/post-bg.jpg"
catalog: true
tags: ["LLM", "强化学习"]
---
```

常用字段：

| 字段 | 作用 |
| --- | --- |
| `title` / `subtitle` | 标题 / 副标题 |
| `date` | 发布时间，决定排序 |
| `tags` | 标签，会出现在归档页与侧边栏「FEATURED TAGS」 |
| `header-img` | 文章顶部头图，默认用 `img/post-bg.jpg` |
| `header-mask` | 头图暗色遮罩透明度，默认 `0.4` |
| `catalog: true` | 在文章右侧生成目录 |
| `mathjax: true` | 需要渲染 `$...$` 公式时加上 |
| `header-style: text` | 用纯色文字头图代替图片 |
| `no-catalog: true` | 不显示右侧目录 |

### 从笔记到文章

平时笔记写在 **飞书文档** 或 **Obsidian** 里，发布流程：

1. 把整理好的内容转成 Markdown
   - Obsidian：笔记本身就是 Markdown，直接复制/导出
   - 飞书文档：导出为 Word（.docx），用 pandoc 转成 Markdown：
     ```bash
     pandoc 笔记.docx -t gfm --extract-media=./media -o 笔记.md
     ```
2. 用 `new-post.mjs` 生成文章文件（或手动新建），把正文粘贴进去
3. 提交并推送：

```bash
git add .
git commit -m "post: GRPO 学习笔记"
git push
```

推送后 GitHub Pages 会自动用 Jekyll 重新构建（一般 1 分钟内生效）。

> 图片：可以引用外链图片，也可以把图片放到 `img/in-post/` 下，正文用 `../img/in-post/xxx.png` 引用。Obsidian 的本地图片需要一起复制上传。

## 改站点信息

`_config.yml` 里常用项：

| 想改什么 | 字段 |
| --- | --- |
| 博客标题（导航栏品牌 / 页脚） | `title` |
| SEO 标题 | `SEOTitle` |
| 站点描述 / 关键词 | `description` / `keyword` |
| 站点地址 | `url`（`https://shengye-luzx.github.io`）+ `baseurl: "/blog"` |
| 每页文章数 | `paginate` |
| 侧边栏头像 | `sidebar-avatar`（指向 `img/avatar.png`） |
| 侧边栏简介 | `sidebar-about-description` |
| 头图默认图 | `header-img` |
| 友链 | `friends`（已注释，取消注释后按格式添加） |
| 统计 / 评论 | `ga_track_id` / `ba_track_id` / `disqus_username`（默认关闭） |

- 换头像：覆盖 `img/avatar.png`（侧边栏、OG 分享图）和 `img/favicon.png`（浏览器标签图标）
- 关于页正文：改 `_includes/about/zh.md` 和 `_includes/about/en.md`

## 本地预览（可选）

GitHub Pages 的构建在云端完成，本地不预览也能发布。想本地预览需要 Ruby + Jekyll：

```bash
gem install jekyll jekyll-paginate
jekyll serve --baseurl ""
```

不装也行——改完 push，等 Pages 构建完成刷新网页看效果。

## 部署说明

- 仓库：`Shengye-luzx/blog`（仓库名即路径，所以站点在 `/blog/`）
- Pages 设置：**Settings → Pages → Source: Deploy from a branch → main / (root)**，GitHub 自动用 Jekyll 构建
- `baseurl: "/blog"` 与仓库名保持一致；如果以后换仓库名或自定义域名，记得同步改 `url`、`baseurl`

## 许可

主题与代码基于 [Hux Blog](https://github.com/Huxpro/huxpro.github.io)，遵循 [Apache-2.0](https://github.com/Shengye-luzx/blog/blob/main/LICENSE)；文章内容版权归作者所有。
