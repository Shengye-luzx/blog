#!/usr/bin/env node
/**
 * 新建一篇文章
 * 用法：
 *   node scripts/new-post.mjs "文章标题"
 *   node scripts/new-post.mjs "GRPO 学习笔记" --tags "LLM,强化学习" --subtitle "一句话副标题" --slug grpo-notes
 */
import fs from 'node:fs';
import path from 'node:path';

const ROOT = path.resolve(import.meta.dirname, '..');
const POSTS_DIR = path.join(ROOT, '_posts');

const argv = process.argv.slice(2).filter((a) => a !== '--');
const flags = {};
let title = '';
for (let i = 0; i < argv.length; i++) {
  if (argv[i].startsWith('--')) {
    flags[argv[i].slice(2)] = argv[i + 1] ?? '';
    i++;
  } else if (!title) {
    title = argv[i];
  }
}
if (!title) {
  console.error('用法：node scripts/new-post.mjs "文章标题" [--tags "标签1,标签2"] [--subtitle "..."] [--slug xxx]');
  process.exit(1);
}

// 标题 → 文件名片段：保留中文、字母、数字，其余变成连字符
function slugify(text) {
  return (
    String(text)
      .trim()
      .toLowerCase()
      .replace(/[\s_]+/g, '-')
      .replace(/[^\p{L}\p{N}-]+/gu, '')
      .replace(/-{2,}/g, '-')
      .replace(/^-+|-+$/g, '') || 'post'
  );
}

const now = new Date();
const pad = (n) => String(n).padStart(2, '0');
const dateStr = `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`;
const timeStr = `${pad(now.getHours())}:${pad(now.getMinutes())}:00`;

const slug = (flags.slug || slugify(title)).trim();
const subtitle = flags.subtitle || '';
const tags = (flags.tags || '笔记')
  .split(/[,，]/)
  .map((t) => t.trim())
  .filter(Boolean);

const fileName = `${dateStr}-${slug}.md`;
const filePath = path.join(POSTS_DIR, fileName);
if (fs.existsSync(filePath)) {
  console.error(`❌ 已经存在：_posts/${fileName}`);
  process.exit(1);
}

const content = `---
layout: post
title: "${title.replace(/"/g, '\\"')}"
subtitle: "${subtitle.replace(/"/g, '\\"')}"
date: ${dateStr} ${timeStr}
author: "路智翔"
header-img: "img/post-bg.jpg"
catalog: true
tags: [${tags.map((t) => `"${t}"`).join(', ')}]
---

正文从这里开始……

## 一级小节

- 列表项
- 列表项

### 代码示例

\`\`\`python
print("hello, blog")
\`\`\`
`;

fs.mkdirSync(POSTS_DIR, { recursive: true });
fs.writeFileSync(filePath, content, 'utf8');
console.log(`\n✅ 已创建：_posts/${fileName}`);
console.log('   写完直接 git add / commit / push，GitHub Pages 会自动重新构建。\n');
