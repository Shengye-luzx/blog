---
layout: post
title: "这个主页和博客是怎么搭起来的"
subtitle: "主页自己写，博客用开源的 Hux Blog，全部免费托管在 GitHub Pages"
date: 2026-12-21 10:00:00
author: "路智翔"
header-img: "img/post-bg.jpg"
catalog: true
tags: ["建站", "GitHub Pages"]
---

这个个人主页和博客完全免费托管在 **GitHub Pages** 上，没有租服务器。整站拆成两块：主页和博客。

## 两个仓库

| 仓库 | 地址 | 内容 |
| --- | --- | --- |
| `Shengye-luzx.github.io` | 主页 `https://shengye-luzx.github.io/` | 自己写的静态主页 |
| `blog` | 博客 `https://shengye-luzx.github.io/blog/` | Hux Blog 主题的 Jekyll 博客 |

GitHub Pages 的规则是：命名成 `<用户名>.github.io` 的仓库是用户站点，占根路径；其他仓库是项目站点，占 `/<仓库名>/` 子路径。所以博客仓库叫 `blog`，地址刚好是 `/blog/`。

## 主页

主页是一个自己写的单页静态站：一个 Node 构建脚本把 `site.config.mjs` 里的配置渲染成 HTML，样式手写在 CSS 里，没有前端框架。

想改名字、简介、项目列表，动 `site.config.mjs` 就行；换配色改 `static/css/site.css` 开头的变量。推送后 GitHub Actions 会自动构建并部署。

## 博客

博客用的是开源的 [Hux Blog](https://github.com/Huxpro/huxpro.github.io) 主题（Apache-2.0 协议），GitHub Pages 原生支持 Jekyll，推送后自动构建，不需要自己配 CI。

目录里最重要的是这几个：

- `_config.yml`：站点名、作者、头像、社交链接、分页等
- `_posts/`：文章，文件名是 `YYYY-MM-DD-标题.md`
- `_includes/about/zh.md`：关于页的内容
- `img/`：头像与文章头图

文章开头的元信息长这样：

```yaml
---
layout: post
title: "文章标题"
subtitle: "一句话副标题"
date: 2026-12-22 10:00:00
author: "路智翔"
header-img: "img/home-bg.jpg"
catalog: true
tags: ["LLM", "学习笔记"]
---
```

`catalog: true` 会在文章右侧生成目录；写了 `mathjax: true` 会加载公式渲染。

## 平时怎么更新

看论文、做实验时，笔记一般先写在 **飞书共享文档** 或者 **Obsidian** 里。攒成一篇之后就把它整理成 Markdown，放到 `_posts/` 里，写好开头的元信息，提交推送，GitHub Pages 会在一分钟内重新构建。

所以流程大概是这样：

```text
飞书文档 / Obsidian 笔记
        ↓  整理成 Markdown
   _posts/2026-12-22-xxx.md
        ↓  git push
  GitHub Pages 自动构建
```

## 之后可以加什么

- 评论系统
- 友情链接（在 `_config.yml` 的 `friends` 里加）
- 自定义域名

不过这些都等有需要的时候再说。先把文章写起来。
