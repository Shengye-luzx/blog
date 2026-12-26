# 路智翔的博客（Hux Blog 主题）

路智翔（Luzx）的个人博客，部署在 GitHub Pages：

- 博客：<https://shengye-luzx.github.io/blog/>
- 主页：<https://shengye-luzx.github.io/>

主题来自开源的 [Hux Blog](https://github.com/Huxpro/huxpro.github.io)（[Apache-2.0](./LICENSE) 协议），在其基础上做了清理与适配（去掉原作者的个人内容、统计/评论/广告配置，部署到 `/blog/` 子路径）。文章与站点配置均为自己的内容。

---

## 目录结构

```
.
├── _config.yml              # ⭐ 站点配置：标题、描述、头像、社交链接、分页、友链……
├── _posts/                  # ⭐ 文章：一个 Markdown 文件一篇（YYYY-MM-DD-标题.md）
├── _includes/               # 页面片段（导航、页脚、侧边栏、关于页内容…）
│   └── about/zh.md, en.md   # 关于页正文（中 / 英）
├── _layouts/                # 页面模板（default / page / post / keynote）
├── about.html               # /about/ 关于页
├── archive.html             # /archive/ 归档 + 标签筛选页
├── index.html               # 首页文章列表
├── search.json              # 站内搜索用的数据
├── img/                     # 头像、favicon、头图、微信图标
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
header-img: "img/home-bg.jpg"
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
| `catalog: true` | 在文章右侧生成目录 |
| `header-img` | 文章顶部头图，默认用 `img/post-bg.jpg` |
| `mathjax: true` | 需要渲染 `$...$` 公式时加上 |
| `header-style: text` | 用纯色文字头图代替图片 |
| `no-catalog: true` | 不显示右侧目录 |

### 从笔记到文章

平时笔记写在 **飞书共享文档** 或 **Obsidian** 里，发布流程：

1. 把整理好的内容导出/复制为 Markdown
2. 放进 `_posts/`，文件名用 `YYYY-MM-DD-english-slug.md`
3. 补好上面的 front matter
4. 提交并推送：

```bash
git add .
git commit -m "post: GRPO 学习笔记"
git push
```

推送后 GitHub Pages 会自动用 Jekyll 重新构建（一般 1 分钟内生效）。

> 图片：可以在文章里直接引用外链图片，或者把图片放到 `img/` 里用相对路径 `../img/xxx.png` / `img/xxx.png`（建议用 `img/in-post/` 分类存放）。Obsidian 里的本地图片需要一起上传。

## 改站点信息

`_config.yml` 里常用项：

| 想改什么 | 字段 |
| --- | --- |
| 博客标题（导航栏品牌 / 页脚） | `title` |
| SEO 标题 | `SEOTitle` |
| 站点描述 / 关键词 | `description` / `keyword` |
| 站点地址 | `url`（目前 `https://shengye-luzx.github.io`）+ `baseurl: "/blog"` |
| 每页文章数 | `paginate` |
| 侧边栏头像 | `sidebar-avatar`（现在指向 `img/avatar.png`） |
| 侧边栏简介 | `sidebar-about-description` |
| 头图默认图 | `header-img` |
| 友链 | `friends`（已注释，取消注释后按格式添加） |
| 统计 / 评论 | `ga_track_id` / `ba_track_id` / `disqus_username`（默认关闭） |

换头像：直接覆盖 `img/avatar.png`（侧边栏、OG 分享图）和 `img/favicon.png`（浏览器标签图标）。

关于页正文：改 `_includes/about/zh.md` 和 `_includes/about/en.md`。

## 本地预览（可选）

GitHub Pages 的构建在云端完成，本地不预览也能发布。如果想本地预览，需要 Ruby + Jekyll：

```bash
gem install jekyll jekyll-paginate
bundle exec jekyll serve --baseurl ""   # 或用 jekyll serve
```

不装也行——改完 push，等 GitHub Actions / Pages 构建完成刷新网页看效果。

## 部署说明

- 仓库：`Shengye-luzx/blog`（仓库名就是路径，所以站点在 `/blog/`）
- Pages 设置：**Settings → Pages → Source: Deploy from a branch → main / (root)**，GitHub 会自动用 Jekyll 构建
- `_config.yml` 里的 `baseurl: "/blog"` 与仓库名保持一致；如果以后换仓库名/自定义域名，记得同步改 `url`、`baseurl`

## 许可

主题与代码基于 [Hux Blog](https://github.com/Huxpro/huxpro.github.io)，遵循 [Apache-2.0](./LICENSE)；文章内容版权归作者所有。
