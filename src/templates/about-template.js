'use strict';
const site = require('../config/site.config');
const { esc, dateTime } = require('../atoms/html');
const { aboutSeo } = require('../lib/seo');
const { header, footer } = require('../organisms/site-chrome');
/**
 * About / author page (E-E-A-T): who writes LearnWithAbid, what experience
 * backs the articles, how each article is made, and how to report a mistake.
 * Generated for both languages so the Person entity's mainEntityOfPage
 * always resolves to a real, crawlable author page.
 */
const copy = {
  en: {
    title: 'About Abid Hasan — Author of LearnWithAbid',
    kicker: 'About the author',
    role: site.author.role,
    intro: [
      'Assalamu alaikum, I am Abid Hasan — a final-year Computer Science & Engineering undergraduate at Southeast University in Bangladesh, and the person behind LearnWithAbid.',
      'I am not writing as a distant expert. I write as a student who is learning these topics seriously — in class, in research, and by building real projects — and explaining them the way I wish someone had explained them to me: one topic at a time, with worked numbers, code, diagrams and interactive simulations you can play with.',
    ],
    topicsTitle: 'What I write about',
    topics: [
      ['Machine learning & neural networks', 'Backpropagation, gradient descent, logistic regression and the foundations underneath modern AI.'],
      ['Computer vision & generative AI', 'Vision Transformers, latent diffusion, segmentation and how models learn to see and generate.'],
      ['Privacy-preserving AI', 'Federated learning and explainable AI — how models can learn from sensitive data without centralising it, and how we check their reasoning.'],
      ['Databases & web development', 'SQL, indexing and the practical web skills behind the projects I build.'],
    ],
    proofTitle: 'Experience behind the articles',
    proof: [
      ['Open-source contributor', 'Dozens of merged pull requests in public projects including Home Assistant and Ant Design — real code review, real maintainers, real users.'],
      ['Builder of live products', 'Panic Support (a mental-health support web app), FindIt (campus lost & found) and this blog — designed, built and maintained end to end.'],
      ['Research direction', 'My thesis-track work is on privacy-preserving and federated learning, which is why those topics get the deepest treatment here.'],
      ['Learning in public', 'An AI learning path, experiments and code live on my GitHub; articles link back to the code whenever there is code to show.'],
    ],
    processTitle: 'How each article is made',
    process: [
      'It starts from something I am actually studying or building — a course topic, a research paper, or a problem in one of my projects.',
      'The explanation is built around a small worked example with real numbers, then the formula, then runnable code — never formula first.',
      'Diagrams are drawn for the article and labelled as original. Photographs are real, downloaded, compressed and credited with their source and licence under the image.',
      'Where an idea moves, there is an interactive simulation so you can change a value and watch what happens instead of taking my word for it.',
      'Every article is published in English with a Bangla version, because technical topics should not be locked behind one language.',
    ],
    trustTitle: 'Corrections & trust',
    trust: 'I am a student, so mistakes are possible — and fixable. If you spot an error, an unclear step or a broken simulation, tell me through GitHub or LinkedIn and I will correct the article and update its date. Articles show their published and updated dates so you can judge how current they are. Nothing here is medical, financial or professional advice; it is education, written to be checked.',
    latestTitle: 'Latest articles',
    elsewhereTitle: 'Find me elsewhere',
    allArticles: '← All articles',
  },
  bn: {
    title: 'আবিদ হাসান সম্পর্কে — LearnWithAbid-এর লেখক',
    kicker: 'লেখক সম্পর্কে',
    role: site.author.roleBn,
    intro: [
      'আসসালামু আলাইকুম, আমি আবিদ হাসান — বাংলাদেশের সাউথইস্ট ইউনিভার্সিটির কম্পিউটার সায়েন্স অ্যান্ড ইঞ্জিনিয়ারিংয়ের শেষ বর্ষের শিক্ষার্থী, আর LearnWithAbid-এর পেছনের মানুষটা আমিই।',
      'আমি দূরের কোনো বিশেষজ্ঞ হিসেবে লিখি না। আমি লিখি একজন শিক্ষার্থী হিসেবে, যে এই বিষয়গুলো মন দিয়ে শিখছে — ক্লাসে, গবেষণায়, আর সত্যিকারের প্রজেক্ট বানিয়ে — আর বোঝাই ঠিক যেভাবে আমি নিজে বুঝতে চেয়েছিলাম: একবারে একটা বিষয়, হিসাবসহ উদাহরণ, কোড, ডায়াগ্রাম আর নিজে চালিয়ে দেখার মতো ইন্টারঅ্যাক্টিভ সিমুলেশন দিয়ে।',
    ],
    topicsTitle: 'আমি যা নিয়ে লিখি',
    topics: [
      ['মেশিন লার্নিং ও নিউরাল নেটওয়ার্ক', 'ব্যাকপ্রোপাগেশন, গ্রেডিয়েন্ট ডিসেন্ট, লজিস্টিক রিগ্রেশন আর আধুনিক AI-এর ভিত্তি।'],
      ['কম্পিউটার ভিশন ও জেনারেটিভ AI', 'ভিশন ট্রান্সফরমার, ল্যাটেন্ট ডিফিউশন, সেগমেন্টেশন — মডেল কীভাবে দেখতে আর তৈরি করতে শেখে।'],
      ['প্রাইভেসি-রক্ষাকারী AI', 'ফেডারেটেড লার্নিং আর এক্সপ্লেইনেবল AI — সংবেদনশীল ডেটা এক জায়গায় না জমিয়েও মডেল কীভাবে শিখতে পারে, আর তার যুক্তি কীভাবে যাচাই করা যায়।'],
      ['ডেটাবেস ও ওয়েব ডেভেলপমেন্ট', 'SQL, ইনডেক্সিং আর আমার প্রজেক্টগুলোর পেছনের ব্যবহারিক ওয়েব দক্ষতা।'],
    ],
    proofTitle: 'আর্টিকেলগুলোর পেছনের অভিজ্ঞতা',
    proof: [
      ['ওপেন-সোর্স কন্ট্রিবিউটর', 'Home Assistant ও Ant Design-সহ নানা পাবলিক প্রজেক্টে ডজন ডজন মার্জ হওয়া পুল রিকোয়েস্ট — সত্যিকারের কোড রিভিউ, মেইনটেইনার আর ব্যবহারকারী।'],
      ['লাইভ প্রোডাক্টের নির্মাতা', 'Panic Support (মানসিক স্বাস্থ্য সহায়তার ওয়েব অ্যাপ), FindIt (ক্যাম্পাসের হারানো-পাওয়া) আর এই ব্লগ — শুরু থেকে শেষ পর্যন্ত নিজে ডিজাইন, তৈরি ও রক্ষণাবেক্ষণ।'],
      ['গবেষণার দিক', 'আমার থিসিস-ট্র্যাকের কাজ প্রাইভেসি-রক্ষাকারী ও ফেডারেটেড লার্নিং নিয়ে, তাই এই বিষয়গুলো এখানে সবচেয়ে গভীরভাবে আসে।'],
      ['সবার সামনে শেখা', 'AI লার্নিং পাথ, এক্সপেরিমেন্ট আর কোড আমার GitHub-এ আছে; কোড থাকলে আর্টিকেল থেকে সেখানে লিংক দেওয়া থাকে।'],
    ],
    processTitle: 'প্রতিটি আর্টিকেল যেভাবে তৈরি হয়',
    process: [
      'শুরুটা হয় এমন কিছু থেকে যা আমি সত্যিই পড়ছি বা বানাচ্ছি — কোর্সের বিষয়, গবেষণাপত্র, বা আমার কোনো প্রজেক্টের সমস্যা।',
      'ব্যাখ্যাটা সাজানো হয় ছোট্ট একটা হিসাবসহ উদাহরণ দিয়ে, তারপর সূত্র, তারপর চালানো যায় এমন কোড — কখনোই সূত্র দিয়ে শুরু নয়।',
      'ডায়াগ্রাম আর্টিকেলের জন্যই আঁকা হয় এবং অরিজিনাল হিসেবে চিহ্নিত থাকে। ছবি হয় সত্যিকারের, ডাউনলোড ও কমপ্রেস করে উৎস ও লাইসেন্সসহ ক্রেডিট দেওয়া থাকে।',
      'যে ধারণাটা নড়াচড়া করে, সেখানে থাকে ইন্টারঅ্যাক্টিভ সিমুলেশন — আমার কথা বিশ্বাস না করে নিজে মান বদলে দেখতে পারবে কী হয়।',
      'প্রতিটি আর্টিকেল ইংরেজির পাশাপাশি বাংলাতেও প্রকাশিত হয়, কারণ কারিগরি বিষয় একটা ভাষার আড়ালে আটকে থাকা উচিত নয়।',
    ],
    trustTitle: 'সংশোধন ও আস্থা',
    trust: 'আমি শিক্ষার্থী, তাই ভুল হতেই পারে — আর তা ঠিকও করা যায়। কোনো ভুল, অস্পষ্ট ধাপ বা ভাঙা সিমুলেশন চোখে পড়লে GitHub বা LinkedIn-এ জানাও; আমি আর্টিকেল ঠিক করে তারিখ আপডেট করে দেব। প্রতিটি আর্টিকেলে প্রকাশ ও আপডেটের তারিখ থাকে, যাতে বুঝতে পারো লেখাটা কতটা হালনাগাদ। এখানকার কিছুই চিকিৎসা, আর্থিক বা পেশাদার পরামর্শ নয়; এটা শিক্ষা — যাচাই করে পড়ার জন্যই লেখা।',
    latestTitle: 'সর্বশেষ আর্টিকেল',
    elsewhereTitle: 'আমাকে আরও যেখানে পাবে',
    allArticles: '← সব আর্টিকেল',
  },
};
const style = `<style>
.about-main{max-width:860px}
.about-hero{display:flex;gap:26px;align-items:center;background:var(--paper);border:1px solid var(--line);border-radius:20px;padding:34px;box-shadow:0 2px 6px rgba(28,36,48,.06),0 14px 32px rgba(28,36,48,.08)}
.about-avatar{width:128px;height:128px;border-radius:50%;object-fit:cover;flex:none;border:3px solid var(--accent-soft)}
.about-kicker{margin:0;text-transform:uppercase;letter-spacing:.08em;font-size:.8rem;font-weight:700;color:var(--accent)}
.about-hero h1{margin:.15em 0 .1em}
.about-role{margin:0;color:var(--muted);font-weight:600}
.about-links{list-style:none;display:flex;flex-wrap:wrap;gap:10px;margin:18px 0 0;padding:0}
.about-links a{display:inline-flex;align-items:center;min-height:44px;padding:8px 18px;border:1px solid var(--line);border-radius:999px;background:var(--bg);color:var(--ink);font-weight:700;text-decoration:none}
.about-links a:hover{border-color:var(--accent);color:var(--accent)}
.about-main section{margin-top:38px}
.about-main h2{font-family:var(--serif);line-height:1.35;margin:0 0 14px;scroll-margin-top:90px}
.about-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.about-card{background:var(--paper);border:1px solid var(--line);border-radius:16px;padding:20px 22px}
.about-card h3{margin:0 0 8px;font-size:1.05rem;line-height:1.45}
.about-card p{margin:0;color:var(--ink-soft)}
.about-steps{margin:0;padding-left:1.3em}
.about-steps li{margin:10px 0}
.about-latest{list-style:none;margin:0;padding:0}
.about-latest li{display:flex;justify-content:space-between;gap:16px;padding:12px 2px;border-bottom:1px solid var(--line)}
.about-latest a{font-weight:700;text-decoration:none;color:var(--ink)}
.about-latest a:hover{color:var(--accent)}
.about-latest time{color:var(--muted);white-space:nowrap;font-size:.92rem}
.about-main,.about-hero>div{min-width:0}.about-links li{max-width:100%}.about-links a{max-width:100%;text-align:center;overflow-wrap:anywhere}@media(max-width:680px){.about-hero{flex-direction:column;text-align:center;padding:24px 18px;gap:18px}.about-avatar{width:104px;height:104px}.about-links{justify-content:center}.about-grid{grid-template-columns:1fr}.about-card{padding:18px}.about-main section{margin-top:30px}.about-latest li{flex-direction:column;gap:2px}.about-latest a{display:inline-flex;align-items:center;min-height:44px;overflow-wrap:anywhere}}
</style>`;
function aboutPage(lang = 'en', posts = []) {
  const bn = lang === 'bn';
  const c = copy[bn ? 'bn' : 'en'];
  const a = site.author;
  const altUrl = bn ? '/about.html' : '/bn/about.html';
  const links = [[a.url, 'Portfolio'], [a.github, 'GitHub'], [a.linkedin, 'LinkedIn'],
    ['/blogs.html', bn ? 'সব আর্টিকেল' : 'All articles']].filter(([href]) => href);
  const latest = posts.slice(0, 5).map(p => {
    const href = bn && p.bnUrl ? p.bnUrl : p.url;
    const title = bn ? (p.titleBn || p.title) : p.title;
    return `<li><a href="${esc(href)}">${esc(title)}</a>${dateTime(p.date)}</li>`;
  }).join('');
  const cards = items => `<div class="about-grid">${items.map(([h, p]) =>
    `<div class="about-card"><h3>${esc(h)}</h3><p>${esc(p)}</p></div>`).join('')}</div>`;
  return `<!DOCTYPE html>
<html lang="${bn ? 'bn' : 'en'}">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="color-scheme" content="light">
<title>${esc(c.title)}</title>
${aboutSeo(lang)}
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Hind+Siliguri:wght@400;600;700&family=Noto+Serif+Bengali:wght@600;700;800&family=IBM+Plex+Mono:wght@400&display=swap" rel="stylesheet">
<link rel="stylesheet" href="/assets/css/article.css?v=2">
<link rel="stylesheet" href="/assets/css/premium.css?v=9">
${style}
</head>
<body data-page-lang="${bn ? 'bn' : 'en'}">
<a class="skip-link" href="#main-content">${bn ? 'মূল কনটেন্টে যান' : 'Skip to content'}</a>
${header(altUrl, bn ? 'bn' : 'en')}
<main class="about-main" id="main-content" tabindex="-1">
<div class="about-hero">
  <img class="about-avatar" src="${esc(a.avatar.replace('s=160', 's=256'))}" alt="${esc(a.name)}" width="128" height="128" fetchpriority="high" decoding="async">
  <div>
    <p class="about-kicker">${esc(c.kicker)}</p>
    <h1>${esc(a.name)}</h1>
    <p class="about-role">${esc(c.role)}</p>
    <ul class="about-links">${links.map(([href, label]) => `<li><a href="${esc(href)}"${href.startsWith('http') ? ' target="_blank" rel="noopener noreferrer"' : ''}>${esc(label)}</a></li>`).join('')}</ul>
  </div>
</div>
${c.intro.map(p => `<p>${esc(p)}</p>`).join('\n')}
<section aria-labelledby="about-topics"><h2 id="about-topics">${esc(c.topicsTitle)}</h2>${cards(c.topics)}</section>
<section aria-labelledby="about-proof"><h2 id="about-proof">${esc(c.proofTitle)}</h2>${cards(c.proof)}</section>
<section aria-labelledby="about-process"><h2 id="about-process">${esc(c.processTitle)}</h2>
<ol class="about-steps">${c.process.map(s => `<li>${esc(s)}</li>`).join('')}</ol></section>
<section aria-labelledby="about-trust"><h2 id="about-trust">${esc(c.trustTitle)}</h2><p>${esc(c.trust)}</p></section>
${latest ? `<section aria-labelledby="about-latest"><h2 id="about-latest">${esc(c.latestTitle)}</h2><ul class="about-latest">${latest}</ul></section>` : ''}
<p><a href="/blogs.html">${esc(c.allArticles)}</a></p>
</main>
${footer()}
${bn ? '' : '<script src="/assets/js/translations.js" defer></script>\n'}
<script src="/assets/js/i18n.js" defer></script>
</body>
</html>
`;
}
module.exports = { aboutPage };
