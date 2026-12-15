'use strict';
const { esc } = require('../atoms/html');
const { pillarSeo } = require('../lib/seo');
const { header, footer } = require('../organisms/site-chrome');
const { blogCard } = require('../molecules/post-card');
/**
 * Computer Vision pillar hub: the internal-linking home for every vision
 * article. The roadmap links only to posts that exist, so new cluster
 * articles (CNN, U-Net, YOLO, ...) light up automatically on rebuild.
 */
const ROADMAP = [
  { slug: 'cnn', match: /cnn|convolutional/, title: 'CNN: Convolutional Neural Networks', note: 'Filters slide over pixels and build edges into objects — the foundation every vision model stands on.' },
  { slug: 'vision-transformer-explained', match: /vision-transformer/, title: 'Vision Transformer (ViT)', note: 'Cut the image into patches, treat each patch as a token, and let self-attention relate every part to every other part.' },
  { slug: 'graph-convolutional-networks', match: /graph-convolutional|(^|-)gcn(-|$)/, title: 'Graph Convolutional Networks (GCN)', note: 'Images are grids, but many structures are graphs — learn by passing messages between neighbours.' },
  { slug: 'graph-attention-networks', match: /graph-attention|(^|-)gat(-|$)/, title: 'Graph Attention Networks (GAT)', note: 'Not every neighbour deserves equal attention: weight messages by learned importance.' },
  { slug: 'image-segmentation', match: /segmentation(?!.*octree)|semantic-segmentation/, title: 'Image Segmentation Basics', note: 'Label every pixel: semantic vs instance vs panoptic segmentation, explained on one photo.' },
  { slug: 'u-net', match: /u-net|unet/, title: 'U-Net Architecture', note: 'An encoder that compresses, a decoder that expands, and skip connections that keep the fine detail.' },
  { slug: 'yolo', match: /yolo/, title: 'YOLO Object Detection', note: 'One look is enough: bounding boxes, IoU and non-maximum suppression in real time.' },
  { slug: 'clip', match: /(^|-)clip(-|$)/, title: 'CLIP: Images Meet Language', note: 'Train on image–caption pairs so a model can match pictures to words it was never explicitly taught.' },
  { slug: 'latent-diffusion-explained', match: /latent-diffusion/, title: 'Latent Diffusion', note: 'Generate images by denoising in a small compressed space instead of millions of pixels.' },
  { slug: 'gan-vs-diffusion', match: /(^|-)gan(-|$)/, title: 'GAN vs Diffusion Models', note: 'One-shot generation against step-by-step denoising — quality, stability and control compared.' },
  { slug: 'discrete-wavelet-transform', match: /wavelet|dwt/, title: 'Discrete Wavelet Transform', note: 'See an image at multiple scales at once: LL, LH, HL and HH sub-bands.' },
  { slug: 'adaptive-feature-fusion', match: /feature-fusion/, title: 'Adaptive Feature Fusion', note: 'Let the model decide how much to trust each feature map instead of adding them blindly.' },
  { slug: 'octree-segmentation', match: /octree/, title: 'Octree Segmentation', note: 'Divide 3D space only where it matters — sparse voxels for point clouds and medical scans.' },
];
const isVision = p => ['Computer Vision', 'Generative AI'].includes(p.category) ||
  ROADMAP.some(step => step.slug === p.slug || step.match.test(p.slug));
function computerVisionPage(posts) {
  const vision = posts.filter(isVision);
  const bySlug = new Map(posts.map(p => [p.slug, p]));
  const find = step => bySlug.get(step.slug) || posts.find(p => step.match.test(p.slug));
  const steps = ROADMAP.map((step, i) => {
    const post = find(step);
    const title = post ? `<a href="${esc(post.url)}">${esc(step.title)}</a>` : esc(step.title);
    const state = post ? '<span class="pillar-state is-live">Read now</span>' : '<span class="pillar-state">Coming soon</span>';
    return `<li class="pillar-step"><span class="pillar-num" aria-hidden="true">${i + 1}</span><div><h3>${title} ${state}</h3><p>${esc(step.note)}</p>${post && post.bnUrl ? `<p class="pillar-bn"><a href="${esc(post.bnUrl)}" hreflang="bn" lang="bn">বাংলায় পড়ুন →</a></p>` : ''}</div></li>`;
  }).join('\n');
  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="color-scheme" content="light">
<title>Computer Vision and Generative AI Explained — LearnWithAbid</title>
${pillarSeo(vision)}
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Hind+Siliguri:wght@400;600;700&family=Noto+Serif+Bengali:wght@600;700;800&family=IBM+Plex+Mono:wght@400&display=swap" rel="stylesheet">
<link rel="stylesheet" href="/assets/css/article.css?v=2">
<link rel="stylesheet" href="/assets/css/premium.css?v=8">
<style>
.pillar-main{max-width:1120px;margin:0 auto;padding:32px 20px 64px}
.pillar-hero{max-width:820px}
.pillar-kicker{text-transform:uppercase;letter-spacing:.14em;font-weight:700;color:#0e6b62;font-size:.85rem}
.pillar-hero h1{font-size:clamp(2rem,5vw,3.2rem);line-height:1.12;margin:.3em 0}
.pillar-lede{font-size:1.15rem;line-height:1.7}
.pillar-bn-box{background:#eef6f3;border:1px solid #cfe3dc;border-radius:16px;padding:18px 22px;margin:26px 0;line-height:1.75}
.pillar-steps{list-style:none;padding:0;margin:24px 0;display:grid;gap:14px}
.pillar-step{display:flex;gap:16px;background:#fffdf7;border:1px solid #e7ddc8;border-radius:16px;padding:18px 20px}
.pillar-num{flex:0 0 40px;width:40px;height:40px;border-radius:50%;background:#0e6b62;color:#fff;font-weight:800;display:grid;place-items:center}
.pillar-step h3{margin:.15em 0 .35em}
.pillar-step p{margin:.2em 0;line-height:1.65}
.pillar-state{font-size:.72rem;font-weight:700;text-transform:uppercase;letter-spacing:.08em;background:#eee7d6;border-radius:999px;padding:3px 10px;vertical-align:middle;white-space:nowrap}
.pillar-state.is-live{background:#0e6b62;color:#fff}
.pillar-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(300px,100%),1fr));gap:20px;margin:20px 0}
@media(max-width:640px){.pillar-main{padding:24px 16px 48px}.pillar-step{padding:14px;gap:12px}.pillar-step>div{min-width:0}.pillar-num{flex-basis:32px;width:32px;height:32px}.pillar-lede{font-size:1.05rem}}
</style>
</head>
<body>
<a class="skip-link" href="#main-content">Skip to content</a>
${header()}
<main class="pillar-main" id="main-content" tabindex="-1">
<nav aria-label="Breadcrumb"><a href="/">Home</a> › <a href="/blogs.html">Blog</a> › <span aria-current="page">Computer Vision</span></nav>
<section class="pillar-hero">
<p class="pillar-kicker">Topic hub · Computer Vision &amp; Generative AI</p>
<h1>Computer Vision and Generative AI, Explained Visually</h1>
<p class="pillar-lede">How does a computer actually <em>see</em>? This hub collects every LearnWithAbid article on computer vision and generative AI in one learning path — from convolutional filters and Vision Transformers to segmentation, object detection and diffusion models that generate new images. Each article explains one idea in depth with diagrams, a worked example, code and an interactive simulation you can play with, in English with a full Bangla version.</p>
<div class="pillar-bn-box" lang="bn"><strong>বাংলায় বুঝো:</strong> কম্পিউটার কীভাবে ছবি "দেখে" আর নতুন ছবি বানায় — এই পেজে সেই সব আর্টিকেল এক জায়গায় সাজানো। নিচের ধাপগুলো 순서মতো পড়লে CNN থেকে Vision Transformer, তারপর segmentation, YOLO আর diffusion model পর্যন্ত পুরো ছবিটা পরিষ্কার হয়ে যাবে। প্রতিটি আর্টিকেলের বাংলা সংস্করণও আছে।</div>
</section>
<section aria-labelledby="roadmap-title">
<h2 id="roadmap-title">The learning path</h2>
<p>Start at step 1 if images-as-numbers is new to you; jump straight to the model you need if it is not. Steps marked “Coming soon” are planned articles in this series.</p>
<ol class="pillar-steps">
${steps}
</ol>
</section>
<section aria-labelledby="articles-title">
<h2 id="articles-title">Computer vision articles</h2>
<div class="pillar-grid blog-grid">
${vision.map((p, i) => blogCard(p, 'en', i)).join('\n')}
</div>
<p><a href="/blogs.html?cat=computer+vision">Browse the Computer Vision topic filter →</a> · <a href="/blogs.html">All articles</a></p>
</section>
<section aria-labelledby="faq-title">
<h2 id="faq-title">Common questions</h2>
<h3>What is computer vision in simple words?</h3>
<p>Computer vision is teaching computers to understand images and video: recognising what is in a picture (classification), where it is (detection), which pixels belong to it (segmentation), and increasingly, generating new images from text (generative AI).</p>
<h3>Should I learn CNNs before Vision Transformers?</h3>
<p>Yes — CNNs teach the core ideas (filters, feature maps, hierarchy) with strong built-in assumptions about images. Vision Transformers then make sense as the opposite trade-off: fewer assumptions, more data, attention everywhere.</p>
<h3>Where does generative AI fit in?</h3>
<p>Diffusion models and GANs reuse the same building blocks — U-Nets, attention, latent spaces — but run them in reverse: instead of reading an image, they create one. That is why they live on this hub next to the recognition models.</p>
</section>
</main>
${footer()}
<script src="/assets/js/translations.js" defer></script>
<script src="/assets/js/i18n.js" defer></script>
</body>
</html>
`;
}
module.exports = { computerVisionPage, ROADMAP };
