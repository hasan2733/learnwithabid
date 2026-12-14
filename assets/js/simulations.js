/* LearnWithAbid interactive simulations — standalone Canvas 2D, zero dependencies.
   Usage: <div data-sim="backprop|vit|diffusion|sql|logistic|pale-blue-dot|xai|embedded-iot"
               data-title="…" data-autoplay></div>
   Every sim: play/pause, step, reset, labelled sliders, live status text,
   keyboard (Space play · → step · ← back · R reset), pointer/touch drag,
   prefers-reduced-motion = static first frame, no autoplay, and a plain-text
   "What this shows" fallback that works with canvas/JS animation unavailable. */
(function () {
  "use strict";
  var REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  function rng(seed) { var a = seed >>> 0; return function () {
    a |= 0; a = a + 0x6D2B79F5 | 0; var t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function gauss(r) { return Math.sqrt(-2 * Math.log(r() + 1e-9)) * Math.cos(6.283 * r()); }
  var clamp = function (v, a, b) { return Math.min(b, Math.max(a, v)); };
  var lerp = function (a, b, t) { return a + (b - a) * t; };
  function palette() {
    var dark = document.documentElement.dataset.theme === "dark" ||
      (!document.documentElement.dataset.theme &&
       false);
    return dark
      ? { ink:"#edf3ef", faint:"#8ba098", line:"#2a443f", teal:"#2dd4bf", deep:"#99f6e4",
          gold:"#e3b45c", coral:"#fb923c", card:"#152824", soft:"rgba(45,212,191,.16)" }
      : { ink:"#182420", faint:"#7c8a84", line:"#ddd3bd", teal:"#0f766e", deep:"#0b3d3a",
          gold:"#b8862b", coral:"#c2410c", card:"#fffdf7", soft:"rgba(15,118,110,.13)" };
  }
  function text(ctx, s, x, y, size, color, align, weight) {
    ctx.fillStyle = color; ctx.textAlign = align || "left"; ctx.textBaseline = "middle";
    ctx.font = (weight || 600) + " " + size + "px Inter, system-ui, sans-serif";
    ctx.fillText(s, x, y);
  }
  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath(); ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
  }

  /* ================= 1 · Backpropagation (real 2–4–1 MLP, XOR blobs) ================= */
  var backprop = {
    title: "Backpropagation, one step at a time", kicker: "Neural networks",
    tickMs: 1500,
    desc: "Press Next and walk a single sample through forward pass, loss, chain rule and the weight update — with real numbers at every step.",
    fallback: "Backpropagation in five moves, repeated for every sample: (1) Forward — the sample " +
      "flows through the hidden units (tanh) to a prediction p. (2) Loss — cross-entropy scores " +
      "how wrong p is. (3) Backward — the output error δ = p − y is the starting blame. " +
      "(4) Chain rule — each hidden unit's blame is δ × its outgoing weight × (1 − h²), the " +
      "derivative of tanh. (5) Update — every weight moves a learning-rate-sized step against " +
      "its gradient: w ← w − lr × gradient. Repeat thousands of times and the loss falls; " +
      "that repetition, not any single step, is learning. Use Next/Prev to walk one sample " +
      "through all five moves with the actual numbers.",
    sliders: [
      { id:"lr", label:"Learning rate", min:0.05, max:2, step:0.05, value:0.6, fmt:function(v){return v.toFixed(2);} }],
    PHASES: ["1 · Meet the sample","2 · Forward: hidden units","3 · Forward: prediction",
      "4 · Loss: how wrong?","5 · Backward: output blame δ",
      "6 · Chain rule → hidden unit 1","6 · Chain rule → hidden unit 2",
      "6 · Chain rule → hidden unit 3","6 · Chain rule → hidden unit 4",
      "7 · Gradients for every weight","8 · Update the weights"],
    init: function (s) {
      var r = rng(s.seed); s.data = [];
      [[-1,-1,0],[1,1,0],[-1,1,1],[1,-1,1]].forEach(function (c) {
        for (var i = 0; i < 22; i++) s.data.push({ x:c[0]+gauss(r)*.32, y:c[1]+gauss(r)*.32, t:c[2] });
      });
      s.W1 = Array.from({length:4}, function(){ return [gauss(r)*.9, gauss(r)*.9]; });
      s.b1 = [0,0,0,0]; s.W2 = Array.from({length:4}, function(){ return gauss(r)*.9; });
      s.b2 = 0; s.sample = 0; s.phase = 0; s.history = []; s.loss = [];
      s.updates = 0; s.acc = 0; s.lastLoss = null; s.lastUpdate = null;
    },
    fwd: function (s, x, y) {
      var z1 = s.W1.map(function (w, j) { return w[0]*x + w[1]*y + s.b1[j]; });
      var h = z1.map(function (z) { return Math.tanh(z); });
      var z2 = s.b2 + h.reduce(function (a, v, j) { return a + v * s.W2[j]; }, 0);
      return { z1:z1, h:h, z2:z2, p:1/(1+Math.exp(-z2)) };
    },
    calc: function (s) { /* every number the walkthrough shows, for the current sample */
      var d = s.data[s.sample % s.data.length], f = backprop.fwd(s, d.x, d.y);
      var loss = -(d.t*Math.log(f.p+1e-9) + (1-d.t)*Math.log(1-f.p+1e-9));
      var dOut = f.p - d.t;
      var dH = f.h.map(function (h, j) { return dOut * s.W2[j] * (1 - h*h); });
      return { d:d, f:f, loss:loss, dOut:dOut, dH:dH,
        gW2: f.h.map(function (h) { return dOut * h; }),
        gW1: dH.map(function (dh) { return [dh * d.x, dh * d.y]; }) };
    },
    snap: function (s) {
      return JSON.stringify({ W1:s.W1, b1:s.b1, W2:s.W2, b2:s.b2, sample:s.sample,
        phase:s.phase, loss:s.loss, updates:s.updates, acc:s.acc,
        lastLoss:s.lastLoss, lastUpdate:s.lastUpdate });
    },
    step: function (s, p) {
      s.history.push(backprop.snap(s)); if (s.history.length > 400) s.history.shift();
      if (s.phase < 10) {
        s.phase++;
        if (s.phase === 10) { /* entering Update: actually move the weights, once */
          var c = backprop.calc(s), before = s.W2.slice();
          for (var j = 0; j < 4; j++) {
            s.W1[j][0] -= p.lr * c.gW1[j][0]; s.W1[j][1] -= p.lr * c.gW1[j][1];
            s.b1[j] -= p.lr * c.dH[j]; s.W2[j] -= p.lr * c.gW2[j];
          }
          s.b2 -= p.lr * c.dOut; s.updates++; s.lastLoss = c.loss;
          s.loss.push(c.loss); if (s.loss.length > 220) s.loss.shift();
          var correct = 0;
          s.data.forEach(function (d) { if ((backprop.fwd(s,d.x,d.y).p > .5) === !!d.t) correct++; });
          s.acc = correct / s.data.length;
          s.lastUpdate = before.map(function (w, j) {
            return "w" + (j+1) + " " + w.toFixed(2) + "→" + s.W2[j].toFixed(2); }).join(" · ");
        }
      } else { s.phase = 0; s.sample = (s.sample + 1) % s.data.length; }
    },
    back: function (s) {
      var prev = s.history.pop(); if (!prev) return;
      var o = JSON.parse(prev);
      ["W1","b1","W2","b2","sample","phase","loss","updates","acc","lastLoss","lastUpdate"]
        .forEach(function (k) { s[k] = o[k]; });
    },
    draw: function (ctx, W, H, s, p, C) {
      var c = backprop.calc(s), d = c.d, f = c.f, ph = s.phase;
      var cols = [120, 315, 500], rows = [[175,315],[85,185,285,385],[245]];
      var acts = [[d.x/2+.5, d.y/2+.5], f.h.map(function(v){return v/2+.5;}), [f.p]];
      var activeHidden = ph >= 5 && ph <= 8 ? ph - 5 : -1;
      function edgeDim(kind, j) {
        if (ph === 1) return kind === "in" ? 1 : .12;
        if (ph === 2 || ph === 3) return kind === "out" ? 1 : .18;
        if (ph === 4) return kind === "out" ? 1 : .12;
        if (activeHidden >= 0) return j === activeHidden ? 1 : .1;
        if (ph >= 9) return 1;
        return .55;
      }
      function edge(x1,y1,x2,y2,w,kind,j) {
        ctx.strokeStyle = ph >= 4 && ph <= 8 ? C.coral : (w >= 0 ? C.teal : C.coral);
        ctx.globalAlpha = clamp(Math.abs(w)/2.2,.15,.95) * edgeDim(kind,j);
        ctx.lineWidth = 1 + Math.min(7, Math.abs(w)*2.4) + (j === activeHidden ? 2 : 0);
        ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2); ctx.stroke(); ctx.globalAlpha = 1;
      }
      s.W1.forEach(function (w, j) { edge(cols[0],rows[0][0],cols[1],rows[1][j],w[0],"in",j);
                                     edge(cols[0],rows[0][1],cols[1],rows[1][j],w[1],"in",j); });
      s.W2.forEach(function (w, j) { edge(cols[1],rows[1][j],cols[2],rows[2][0],w,"out",j); });
      cols.forEach(function (x, ci) { rows[ci].forEach(function (y, ri) {
        var hot = (ph===0&&ci===0)||(ph===1&&ci===1)||(ph>=2&&ph<=4&&ci===2)||
                  (ci===1&&ri===activeHidden)||(ph>=9);
        ctx.beginPath(); ctx.arc(x,y,ci===1?23:27,0,6.283);
        ctx.fillStyle = C.soft; ctx.fill();
        ctx.strokeStyle = hot ? C.gold : C.teal; ctx.lineWidth = hot ? 3.5 : 2; ctx.stroke();
        ctx.beginPath(); ctx.arc(x,y,(ci===1?23:27)*clamp(acts[ci][ri],.08,1),0,6.283);
        ctx.fillStyle = C.teal; ctx.globalAlpha = .55; ctx.fill(); ctx.globalAlpha = 1;
        text(ctx, ci===1 ? f.h[ri].toFixed(2) : acts[ci][ri].toFixed(2), x, y, 12, C.ink, "center", 700);
        if (ci===1) text(ctx,"h"+(ri+1),x-42,y,12,C.faint,"center",700);
      });});
      text(ctx,"x = "+d.x.toFixed(2),cols[0],rows[0][0]-42,13,C.faint,"center",700);
      text(ctx,"y = "+d.y.toFixed(2),cols[0],rows[0][1]+42,13,C.faint,"center",700);
      text(ctx,"target y = "+d.t,cols[2],rows[2][0]-46,14,C.ink,"center",700);
      text(ctx,"p = "+f.p.toFixed(3),cols[2],rows[2][0]+46,14,
           Math.abs(f.p-d.t)>.5 ? C.coral : C.teal,"center",700);
      /* phase banner + progress dots */
      text(ctx, backprop.PHASES[ph], 46, 34, 17, C.deep, "left", 750);
      for (var i=0;i<11;i++){ ctx.beginPath(); ctx.arc(560+i*24,34,i===ph?6:4,0,6.283);
        ctx.fillStyle = i<ph ? C.teal : i===ph ? C.gold : C.line; ctx.fill(); }
      /* loss curve */
      var lx=620, ly=80, lw=215, lh=250;
      text(ctx,"loss per update",lx,ly-20,13,C.faint); ctx.strokeStyle=C.line; ctx.lineWidth=1;
      ctx.strokeRect(lx,ly,lw,lh);
      if (s.loss.length > 1) {
        var mx = Math.max.apply(null, s.loss.concat(.8));
        ctx.strokeStyle = C.gold; ctx.lineWidth = 2.5; ctx.beginPath();
        s.loss.forEach(function (v,i){ var x=lx+lw*i/219, y=ly+lh-(v/mx)*(lh-14)-4;
          i ? ctx.lineTo(x,y) : ctx.moveTo(x,y); }); ctx.stroke();
      }
      text(ctx,"updates "+s.updates,lx,ly+lh+26,14,C.ink,"left",700);
      text(ctx,"acc "+Math.round((s.acc||0)*100)+"%",lx+118,ly+lh+26,14,C.teal,"left",700);
      /* numbers panel */
      var lines = backprop.numbers(s,p,c);
      ctx.fillStyle = C.soft; roundRect(ctx,46,428,788,72,12); ctx.fill();
      lines.forEach(function (ln,i){ text(ctx,ln,66,452+i*26,15.5,C.ink,"left",i?600:700); });
    },
    numbers: function (s, p, c) {
      c = c || backprop.calc(s);
      var f2=function(v){return v.toFixed(2);}, f3=function(v){return v.toFixed(3);};
      switch (s.phase) {
        case 0: return ["Sample:  x = "+f2(c.d.x)+",  y = "+f2(c.d.y)+"   →   correct answer is "+c.d.t,
                        "One sample at a time. Press Next → and follow it through the network."];
        case 1: return ["Each hidden unit:  h = tanh(w₁x + w₂y + b)",
                        "h = ["+c.f.h.map(f2).join(",  ")+"]   (numbers inside the circles)"];
        case 2: return ["Output score  z = "+c.f.h.map(function(h,j){return f2(h)+"×"+f2(s.W2[j]);}).join(" + ")+" + b",
                        "z = "+f2(c.f.z2)+"   →   p = σ(z) = 1/(1+e^−z) = "+f3(c.f.p)];
        case 3: return ["Loss = −[ y·log p + (1−y)·log(1−p) ]   with y = "+c.d.t+", p = "+f3(c.f.p),
                        "Loss = "+f3(c.loss)+(c.loss>.7?"   — confidently wrong, so the lesson will be big.":"   — close. Small loss, small lesson.")];
        case 4: return ["Output blame:  δ = p − y = "+f3(c.f.p)+" − "+c.d.t+" = "+f3(c.dOut),
                        (c.dOut>0?"p is too high → weights feeding the output must shrink.":"p is too low → weights feeding the output must grow.")];
        case 5: case 6: case 7: case 8: { var j=s.phase-5;
          return ["Chain rule for h"+(j+1)+":  δh = δ × w × (1 − h²)",
                  "δh"+(j+1)+" = "+f3(c.dOut)+" × "+f2(s.W2[j])+" × (1 − "+f2(c.f.h[j])+"²) = "+f3(c.dH[j])]; }
        case 9: return ["Gradient = blame × input it multiplied.  ∂L/∂w (output side) = δ × h",
                        "= ["+c.gW2.map(f3).join(",  ")+"]   ·   hidden side uses δh × x and δh × y"];
        default: return ["Update:  w ← w − lr × gradient   (lr = "+p.lr.toFixed(2)+")",
                        "Output weights:  "+(s.lastUpdate||"")+"   ·   Next → for the next sample"];
      }
    },
    status: function (s, p) {
      var easy = ["<strong>Step 1 of 11 — meet the sample.</strong> This point's true class is known; the network doesn't know it yet.",
        "<strong>Forward pass.</strong> Each hidden unit mixes x and y, then tanh squashes it to between −1 and 1.",
        "<strong>Prediction.</strong> The output unit blends the four hidden values and σ turns the score into a probability.",
        "<strong>Loss.</strong> One number for 'how wrong' — near 0 is great, above 0.7 means confidently wrong.",
        "<strong>Backward pass begins.</strong> δ = p − y is the blame every earlier weight will share.",
        "<strong>Chain rule, one unit at a time.</strong> Blame flows back through the weight, scaled by tanh's slope (1 − h²).",
        "<strong>Chain rule.</strong> Same recipe for hidden unit 2 — notice how a saturated h (near ±1) blocks the blame.",
        "<strong>Chain rule.</strong> Hidden unit 3. A bigger outgoing weight means a bigger share of blame.",
        "<strong>Chain rule.</strong> Hidden unit 4 — now every unit knows its share.",
        "<strong>Gradients.</strong> Each weight's gradient = blame × the input it multiplied. Sign says which way is downhill.",
        "<strong>Update.</strong> Every weight took one small step downhill. Press Next for the next sample, or Play to keep learning."];
      return easy[s.phase] + " <em>(" + backprop.numbers(s,p)[1] + ")</em>";
    }
  };

  /* ================= 2 · Vision Transformer attention ================= */
  var vit = {
    title: "How a Vision Transformer looks", kicker: "Vision Transformers",
    desc: "An image becomes patches; each patch attends to the others. Pick a patch and see where it looks.",
    fallback: "The image is cut into a grid of patches, each turned into a vector (a token). " +
      "Self-attention lets every patch weigh how relevant every other patch is: the heat map " +
      "shows those weights for the selected patch. Patches on the same object attend strongly " +
      "to each other, so the model builds object-level meaning without any convolution. " +
      "Smaller patches = more tokens = finer detail but quadratically more attention cost.",
    sliders: [
      { id:"grid", label:"Patches per side", min:4, max:14, step:1, value:8, fmt:function(v){return v+" × "+v+" = "+(v*v)+" tokens";} },
      { id:"temp", label:"Attention temperature", min:0.15, max:1.6, step:0.05, value:0.55, fmt:function(v){return v.toFixed(2);} }],
    init: function (s) { s.sel = 27; },
    feature: function (s, p, i) { /* synthetic patch feature: shape membership + position */
      var n = p.grid, x = (i % n + .5)/n, y = (Math.floor(i/n) + .5)/n;
      var inCircle = Math.hypot(x-.38, y-.42) < .27, inBar = x > .68 && y > .25 && y < .8;
      return { x:x, y:y, f:[inCircle?1:0, inBar?1:0, x, y, inCircle||inBar?0:1] };
    },
    attention: function (s, p) {
      var n = p.grid, sel = clamp(s.sel, 0, n*n-1), a = vit.feature(s,p,sel), out = [];
      for (var i = 0; i < n*n; i++) { var b = vit.feature(s,p,i), dot = 0;
        for (var k = 0; k < 5; k++) dot += a.f[k]*b.f[k] * (k<2?2.2:k===4?1.1:.35);
        out.push(Math.exp(dot / p.temp)); }
      var sum = out.reduce(function(x,y){return x+y;},0);
      return out.map(function(v){ return v/sum; });
    },
    step: function (s, p) { s.sel = (s.sel + 1) % (p.grid*p.grid); },
    back: function (s, p) { s.sel = (s.sel - 1 + p.grid*p.grid) % (p.grid*p.grid); },
    pointer: function (s, p, x, y) { /* x,y in 0..1 of canvas */
      var n = p.grid, gx = (x*880-70)/330, gy = (y*520-80)/330;
      if (gx>=0 && gx<1 && gy>=0 && gy<1) s.sel = Math.floor(gy*n)*n + Math.floor(gx*n);
    },
    draw: function (ctx, W, H, s, p, C) {
      var n = p.grid, att = vit.attention(s,p), sel = clamp(s.sel,0,n*n-1), mx = Math.max.apply(null,att);
      function panel(ox, title, heat) {
        text(ctx,title,ox,52,13,C.faint); var size=330/n;
        for (var i=0;i<n*n;i++){ var f=vit.feature(s,p,i), px=ox+(i%n)*size, py=80+Math.floor(i/n)*size;
          if (heat) { ctx.fillStyle = C.teal; ctx.globalAlpha = .06 + .94*(att[i]/mx); }
          else ctx.fillStyle = f.f[0] ? C.teal : f.f[1] ? C.gold : C.soft;
          ctx.fillRect(px+1,py+1,size-2,size-2); ctx.globalAlpha=1;
          if (i===sel){ ctx.strokeStyle=C.coral; ctx.lineWidth=3; ctx.strokeRect(px+1.5,py+1.5,size-3,size-3); }
        }
      }
      panel(70,"image patches (click one)",false); panel(480,"attention from selected patch",true);
      var top = att.map(function(v,i){return [v,i];}).sort(function(a,b){return b[0]-a[0];}).slice(0,4);
      text(ctx,"strongest links: " + top.map(function(t){return "#"+t[1]+" ("+Math.round(t[0]*100)+"%)";}).join(" · "),
           70, 452, 14, C.ink, "left", 600);
      text(ctx,(n*n)+" tokens → "+(n*n*n*n).toLocaleString()+" attention pairs",70,482,13,C.faint);
    },
    status: function (s,p) { var att=vit.attention(s,p), mx=Math.max.apply(null,att);
      return "<strong>Patch #" + clamp(s.sel,0,p.grid*p.grid-1) + "</strong> puts " +
        Math.round(mx*100) + "% of its attention on its single most relevant patch. " +
        "Lower the temperature to sharpen focus; raise it to spread attention out."; }
  };

  /* ================= 3 · Diffusion denoising ================= */
  var diffusion = {
    title: "Diffusion: noise → structure", kicker: "Generative models",
    desc: "Scrub time backwards: pure noise gradually resolves into a shape, one small denoising step at a time.",
    fallback: "Diffusion models learn to reverse a noising process. Training adds Gaussian noise " +
      "step by step until only static remains; generation runs the film backwards — the model " +
      "predicts a little of the noise at each step and removes it. Here each dot travels from a " +
      "random position to its place in the target shape as t goes from 1 (noise) to 0 (data). " +
      "No single step creates the picture; hundreds of small corrections do.",
    sliders: [
      { id:"t", label:"Timestep t (1 = noise)", min:0, max:1, step:0.01, value:1, fmt:function(v){return v.toFixed(2);} },
      { id:"shape", label:"Target shape", min:0, max:2, step:1, value:0,
        fmt:function(v){return ["two moons","spiral","ring"][v];} }],
    init: function (s) {
      var r = rng(s.seed); s.pts = [];
      for (var i=0;i<460;i++){ var u=r(), target;
        if (i%3===0){ var a=u*6.283; target=[Math.cos(a)*.72, Math.sin(a)*.72]; }        /* ring */
        else if (i%3===1){ var a2=u*4.6; target=[Math.cos(a2)*u*.95, Math.sin(a2)*u*.95]; } /* spiral */
        else { var a3=u*3.14, top=i%2===0;                                                  /* moons */
          target=[Math.cos(a3)*.8+(top?-.18:.18), (top?1:-1)*Math.sin(a3)*.55+(top?.22:-.22)]; }
        s.pts.push({ ring:null, all:target, eps:[gauss(r),gauss(r)], shapePts:null, u:u, i:i });
      }
      /* store per-shape targets deterministically */
      s.pts.forEach(function (pt) { var u=pt.u, r2=rng(s.seed+pt.i*7);
        var a=u*6.283, a2=u*4.6, a3=u*3.14, top=pt.i%2===0;
        pt.shapePts=[ [Math.cos(a3)*.8+(top?-.18:.18),(top?1:-1)*Math.sin(a3)*.55+(top?.22:-.22)],
                      [Math.cos(a2)*u*.95,Math.sin(a2)*u*.95],
                      [Math.cos(a)*.74,Math.sin(a)*.74] ];
        pt.eps=[gauss(r2),gauss(r2)];
      });
      s.playingT = null;
    },
    step: function (s, p, set) { set("t", Math.max(0, p.t - 0.02)); },
    back: function (s, p, set) { set("t", Math.min(1, p.t + 0.02)); },
    pointer: function (s, p, x, y, set) { set("t", clamp(1-x, 0, 1)); },
    draw: function (ctx, W, H, s, p, C) {
      var cx=440, cy=262, scale=205, alpha = 1-p.t; /* signal fraction */
      var keep = Math.sqrt(alpha), noise = Math.sqrt(Math.max(0,1-alpha));
      ctx.strokeStyle=C.line; ctx.strokeRect(cx-scale-30,cy-scale-30,(scale+30)*2,(scale+30)*2);
      s.pts.forEach(function (pt) {
        var tgt = pt.shapePts[p.shape];
        ctx.fillStyle = C.faint; ctx.globalAlpha=.28;
        ctx.beginPath(); ctx.arc(cx+tgt[0]*scale, cy-tgt[1]*scale, 2, 0, 6.283); ctx.fill();
        var x = keep*tgt[0] + noise*pt.eps[0]*.85, y = keep*tgt[1] + noise*pt.eps[1]*.85;
        ctx.fillStyle = p.t<.05 ? C.teal : C.deep; ctx.globalAlpha=.85;
        ctx.beginPath(); ctx.arc(cx+x*scale, cy-y*scale, 3.1, 0, 6.283); ctx.fill();
      });
      ctx.globalAlpha=1;
      /* schedule bar */
      var bx=150,bw=580,by=492;
      ctx.fillStyle=C.soft; roundRect(ctx,bx,by,bw,8,4); ctx.fill();
      ctx.fillStyle=C.teal; roundRect(ctx,bx,by,bw*(1-p.t),8,4); ctx.fill();
      text(ctx,"t = "+p.t.toFixed(2)+"   ·   signal "+Math.round(alpha*100)+"%",440,by-18,14,C.ink,"center",700);
      text(ctx,"noise",bx,by+24,12,C.faint); text(ctx,"data",bx+bw,by+24,12,C.faint,"right");
    },
    status: function (s,p) { return p.t>0.85 ? "<strong>Almost pure noise.</strong> The faint dots are where each point must end up."
      : p.t>0.35 ? "<strong>Structure emerging.</strong> Each step removes a little predicted noise — drag to scrub time."
      : p.t>0.02 ? "<strong>Nearly there.</strong> Late steps fix fine detail, not the overall shape."
      : "<strong>t = 0: a sample.</strong> Run it again (Reset) and the same process makes a different one."; }
  };

  /* ================= 4 · SQL query pipeline ================= */
  var sql = {
    title: "How a SQL query actually runs", kicker: "Databases",
    desc: "Step through FROM → WHERE → GROUP BY → HAVING → ORDER BY and watch rows survive each stage.",
    fallback: "SQL is written SELECT-first but executed FROM-first. WHERE filters individual rows " +
      "before any grouping; GROUP BY collapses survivors into one row per department with " +
      "aggregates like AVG; HAVING then filters those groups (it can use aggregates, WHERE " +
      "cannot); ORDER BY sorts what is left. Changing the salary threshold changes which rows " +
      "reach the grouping stage at all.",
    sliders: [
      { id:"min", label:"WHERE salary >", min:40, max:120, step:5, value:70, fmt:function(v){return "$"+v+"k";} },
      { id:"having", label:"HAVING avg(salary) >", min:50, max:120, step:5, value:80, fmt:function(v){return "$"+v+"k";} }],
    init: function (s) {
      s.rows = [["Ayesha","Data",112],["Rahim","Data",88],["Mina","Data",64],["Tanvir","Web",96],
        ["Sara","Web",74],["Imran","Web",58],["Nila","ML",121],["Arif","ML",104],
        ["Priya","ML",79],["Kamal","Ops",83],["Rupa","Ops",61],["Hasan","Ops",92]]
        .map(function(r){ return {name:r[0],dept:r[1],salary:r[2]}; });
      s.stage = 0;
    },
    stages: ["FROM employees","WHERE salary > ?","GROUP BY dept","HAVING AVG(salary) > ?","ORDER BY avg DESC"],
    groups: function (s, p) {
      var kept = s.rows.filter(function(r){ return r.salary > p.min; }), g = {};
      kept.forEach(function(r){ (g[r.dept] = g[r.dept] || []).push(r); });
      return Object.keys(g).map(function(d){ var rs=g[d];
        return { dept:d, n:rs.length, avg:rs.reduce(function(a,r){return a+r.salary;},0)/rs.length }; })
        .filter(function(x){ return s.stage < 3 || x.avg > p.having; })
        .sort(function(a,b){ return s.stage >= 4 ? b.avg-a.avg : 0; });
    },
    step: function (s) { s.stage = (s.stage + 1) % 5; },
    back: function (s) { s.stage = (s.stage + 4) % 5; },
    draw: function (ctx, W, H, s, p, C) {
      sql.stages.forEach(function (label, i) {
        var x = 46 + i*164, active = i === s.stage, done = i < s.stage;
        ctx.fillStyle = active ? C.teal : C.soft; roundRect(ctx,x,34,150,40,10); ctx.fill();
        text(ctx, label.replace("?", i===1 ? p.min : p.having), x+75, 54, 12.5,
             active ? "#ffffff" : done ? C.deep : C.faint, "center", 700);
        if (i<4) text(ctx,"›",x+157,54,18,C.faint,"center");
      });
      if (s.stage <= 1) {
        s.rows.forEach(function (r, i) {
          var col = Math.floor(i/6), row = i%6, x = 70+col*400, y = 118+row*58;
          var kept = s.stage === 0 || r.salary > p.min;
          ctx.globalAlpha = kept ? 1 : .28;
          ctx.fillStyle = C.card; ctx.strokeStyle = kept && s.stage===1 ? C.teal : C.line;
          roundRect(ctx,x,y,350,44,10); ctx.fill(); ctx.stroke();
          text(ctx,r.name,x+18,y+22,15,C.ink,"left",650);
          text(ctx,r.dept,x+150,y+22,14,C.faint);
          text(ctx,"$"+r.salary+"k",x+332,y+22,15,kept?C.teal:C.coral,"right",700);
          ctx.globalAlpha = 1;
        });
      } else {
        var gs = sql.groups(s,p), maxAvg = 130;
        if (!gs.length) text(ctx,"No groups survive — lower a threshold.",440,260,17,C.coral,"center",650);
        gs.forEach(function (g, i) {
          var y = 140 + i*78;
          text(ctx,g.dept,90,y+16,17,C.ink,"left",700);
          text(ctx,g.n+" people",90,y+40,13,C.faint);
          ctx.fillStyle=C.soft; roundRect(ctx,240,y,430,34,9); ctx.fill();
          ctx.fillStyle=C.teal; roundRect(ctx,240,y,430*(g.avg/maxAvg),34,9); ctx.fill();
          text(ctx,"avg $"+g.avg.toFixed(1)+"k",690,y+17,15,C.deep,"left",700);
        });
        ctx.strokeStyle=C.gold; ctx.setLineDash([5,5]); ctx.beginPath();
        var hx = 240 + 430*(p.having/maxAvg); ctx.moveTo(hx,120); ctx.lineTo(hx,140+gs.length*78);
        ctx.stroke(); ctx.setLineDash([]);
        text(ctx,"HAVING > $"+p.having+"k",hx,108,12,C.gold,"center",700);
      }
    },
    status: function (s,p) {
      var kept = s.rows.filter(function(r){return r.salary>p.min;}).length;
      var msgs = ["<strong>FROM</strong> loads all 12 rows. Nothing is filtered yet.",
        "<strong>WHERE</strong> keeps " + kept + " of 12 rows — it sees rows, not groups, so no AVG() here.",
        "<strong>GROUP BY</strong> collapses survivors into one row per department.",
        "<strong>HAVING</strong> filters groups by their average — this is where aggregates belong.",
        "<strong>ORDER BY</strong> sorts the final groups. SELECT is only evaluated now."];
      return msgs[s.stage];
    }
  };

  /* ================= 5 · Logistic regression ================= */
  var logistic = {
    title: "Logistic regression & the sigmoid", kicker: "Machine learning",
    desc: "A straight boundary, wrapped in a sigmoid, becomes a probability. Train it and watch log-loss fall.",
    fallback: "Logistic regression computes a score z = w·x + b (a straight line in feature space) " +
      "and squashes it through the sigmoid σ(z) = 1/(1+e^-z) to get a probability between 0 and 1. " +
      "The shaded background is that probability everywhere; the dark line is where it equals 0.5. " +
      "Training minimises log-loss, which punishes confident wrong answers far more than hesitant " +
      "ones. Regularisation keeps the weights — and the boundary — from overfitting.",
    sliders: [
      { id:"lr", label:"Learning rate", min:0.05, max:1.5, step:0.05, value:0.5, fmt:function(v){return v.toFixed(2);} },
      { id:"reg", label:"L2 regularisation λ", min:0, max:0.5, step:0.01, value:0.02, fmt:function(v){return v.toFixed(2);} }],
    init: function (s) {
      var r = rng(s.seed); s.data = [];
      for (var i=0;i<90;i++){ var t=i%2, cx=t?.85:-.85, cy=t?.55:-.55;
        s.data.push({x:cx+gauss(r)*.62, y:cy+gauss(r)*.62, t:t}); }
      s.w=[0,0]; s.b=0; s.epoch=0; s.loss=null; s.acc=0;
    },
    step: function (s, p) {
      for (var e=0;e<25;e++){ var gw=[0,0], gb=0, loss=0, correct=0;
        s.data.forEach(function(d){ var z=s.w[0]*d.x+s.w[1]*d.y+s.b, pr=1/(1+Math.exp(-z)), dz=pr-d.t;
          gw[0]+=dz*d.x; gw[1]+=dz*d.y; gb+=dz;
          loss+=-(d.t*Math.log(pr+1e-9)+(1-d.t)*Math.log(1-pr+1e-9));
          if ((pr>.5)===!!d.t) correct++; });
        var n=s.data.length;
        s.w[0]-=p.lr*(gw[0]/n+p.reg*s.w[0]); s.w[1]-=p.lr*(gw[1]/n+p.reg*s.w[1]); s.b-=p.lr*gb/n;
        s.epoch++; s.loss=loss/n; s.acc=correct/n;
      }
    },
    draw: function (ctx, W, H, s, p, C) {
      var ox=110, oy=50, size=420, R=2.6;
      var px=function(x){return ox+(x+R)/(2*R)*size;}, py=function(y){return oy+(R-y)/(2*R)*size;};
      var cell=14;
      for (var gx=0;gx<size;gx+=cell) for (var gy=0;gy<size;gy+=cell){
        var x=((gx+cell/2)/size)*2*R-R, y=R-((gy+cell/2)/size)*2*R;
        var pr=1/(1+Math.exp(-(s.w[0]*x+s.w[1]*y+s.b)));
        ctx.fillStyle = pr>.5 ? C.teal : C.gold; ctx.globalAlpha = Math.abs(pr-.5)*.55;
        ctx.fillRect(ox+gx,oy+gy,cell,cell);
      }
      ctx.globalAlpha=1; ctx.strokeStyle=C.line; ctx.strokeRect(ox,oy,size,size);
      if (Math.abs(s.w[1])>.01 || Math.abs(s.w[0])>.01){ /* boundary w·x+b=0 */
        ctx.strokeStyle=C.deep; ctx.lineWidth=3; ctx.beginPath();
        var pts=[[-R,( -s.b+s.w[0]*R)/ (s.w[1]||1e-9)],[R,(-s.b-s.w[0]*R)/(s.w[1]||1e-9)]];
        if (Math.abs(s.w[1])<Math.abs(s.w[0])) pts=[[(-s.b+s.w[1]*R)/(s.w[0]||1e-9),-R],[(-s.b-s.w[1]*R)/(s.w[0]||1e-9),R]];
        ctx.moveTo(px(clamp(pts[0][0],-R,R)),py(clamp(pts[0][1],-R,R)));
        ctx.lineTo(px(clamp(pts[1][0],-R,R)),py(clamp(pts[1][1],-R,R))); ctx.stroke();
      }
      s.data.forEach(function(d){ ctx.beginPath(); ctx.arc(px(d.x),py(d.y),5.5,0,6.283);
        ctx.fillStyle=d.t?C.teal:C.gold; ctx.fill();
        ctx.strokeStyle=C.card; ctx.lineWidth=1.6; ctx.stroke(); });
      /* sigmoid mini-plot */
      var sx=600, sy=110, sw=220, sh=170;
      text(ctx,"σ(z) = 1 / (1 + e⁻ᶻ)",sx,sy-26,14,C.faint);
      ctx.strokeStyle=C.line; ctx.strokeRect(sx,sy,sw,sh);
      ctx.strokeStyle=C.teal; ctx.lineWidth=2.5; ctx.beginPath();
      for (var i=0;i<=60;i++){ var z=-6+12*i/60, pr2=1/(1+Math.exp(-z));
        var X=sx+sw*i/60, Y=sy+sh-pr2*sh; i?ctx.lineTo(X,Y):ctx.moveTo(X,Y); } ctx.stroke();
      text(ctx,"epoch "+s.epoch,sx,sy+sh+42,15,C.ink,"left",700);
      text(ctx,"log-loss "+(s.loss===null?"—":s.loss.toFixed(3)),sx,sy+sh+72,14,C.faint);
      text(ctx,"accuracy "+Math.round(s.acc*100)+"%",sx,sy+sh+100,14,C.teal,"left",700);
      text(ctx,"w = ["+s.w[0].toFixed(2)+", "+s.w[1].toFixed(2)+"]  b = "+s.b.toFixed(2),sx,sy+sh+128,13,C.faint);
    },
    status: function (s) { return s.epoch
      ? "<strong>Epoch " + s.epoch + "</strong> · log-loss " + s.loss.toFixed(3) + " · accuracy " +
        Math.round(s.acc*100) + "%. Raise λ and retrain — the shading softens as weights shrink."
      : "Press <strong>Play</strong>. Background shading is P(class 1); the line is the 50% boundary."; }
  };

  /* ================= Pale Blue Dot zoom (real NASA image) ================= */
  var paleImg = null;
  var pale = {
    title: "Interactive zoom: find Earth", kicker: "Close-up · Voyager 1 · 1990",
    fallback: "Voyager 1 photographed Earth on 14 February 1990 from about 6 billion " +
      "kilometres away. Earth occupies less than one pixel, visible as a pale speck " +
      "inside a scattered ray of sunlight. Zooming in does not reveal continents or " +
      "cities — only that one faint point of light, which contains everyone we know.",
    sliders: [
      { id:"zoom", label:"Zoom", min:1, max:10, step:0.1, value:3,
        fmt:function(v){return v.toFixed(1)+"×";} }],
    init: function (s) {
      s.dir = 1;
      if (!paleImg) { paleImg = new Image(); paleImg.src = "/assets/images/pale-blue-dot-nasa.webp"; }
    },
    step: function (s, p, setParam) {
      var z = p.zoom + s.dir * 0.25;
      if (z >= 10) { z = 10; s.dir = -1; }
      if (z <= 1) { z = 1; s.dir = 1; }
      setParam("zoom", z);
    },
    back: function (s, p, setParam) { setParam("zoom", Math.max(1, p.zoom - 0.5)); },
    draw: function (ctx, W, H, s, p, C) {
      ctx.fillStyle = "#0a1420"; ctx.fillRect(0, 0, W, H);
      var dx = 0.585, dy = 0.545; /* Earth position in the NASA frame */
      if (paleImg && paleImg.complete && paleImg.naturalWidth) {
        var iw = paleImg.naturalWidth, ih = paleImg.naturalHeight;
        var sw = iw / p.zoom, sh = sw * H / W;
        if (sh > ih) { sh = ih; sw = sh * W / H; }
        var sx = clamp(dx * iw - sw / 2, 0, iw - sw);
        var sy = clamp(dy * ih - sh / 2, 0, ih - sh);
        ctx.drawImage(paleImg, sx, sy, sw, sh, 0, 0, W, H);
        var ex = (dx * iw - sx) / sw * W, ey = (dy * ih - sy) / sh * H;
        /* Distinct interactive close-up treatment: finder frame + marker,
           so this never reads as a second copy of the hero photograph. */
        ctx.fillStyle = "rgba(4,12,24,.72)";
        ctx.fillRect(18, 18, 238, 42);
        ctx.strokeStyle = "rgba(147,197,253,.85)"; ctx.lineWidth = 1.5;
        ctx.strokeRect(18, 18, 238, 42);
        text(ctx, "INTERACTIVE CLOSE-UP", 34, 45, 15, "#dbeafe", "left", 800);
        ctx.strokeStyle = "rgba(147,197,253,.28)"; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(ex, 0); ctx.lineTo(ex, H);
        ctx.moveTo(0, ey); ctx.lineTo(W, ey); ctx.stroke();
        ctx.strokeStyle = "rgba(147,197,253,.95)"; ctx.lineWidth = 2.5;
        ctx.beginPath(); ctx.arc(ex, ey, 30, 0, 6.283); ctx.stroke();
        ctx.beginPath(); ctx.arc(ex, ey, 42, 0, 6.283);
        ctx.strokeStyle = "rgba(147,197,253,.35)"; ctx.stroke();
        ctx.beginPath(); ctx.moveTo(ex + 30, ey); ctx.lineTo(ex + 94, ey - 38); ctx.stroke();
        ctx.fillStyle = "rgba(4,12,24,.78)";
        ctx.fillRect(ex + 100, ey - 68, 252, 42);
        text(ctx, "Earth — less than one pixel", ex + 114, ey - 41, 16, "#dbeafe", "left", 700);
      } else {
        text(ctx, "Loading the NASA photograph…", W / 2, H / 2, 17, "#dbeafe", "center", 600);
        if (paleImg) paleImg.onload = function () {
          document.querySelectorAll("[data-sim='pale-blue-dot'] canvas")
            .forEach(function (c) { c.dispatchEvent(new Event("resize")); });
        };
      }
      text(ctx, "Voyager 1 · 14 Feb 1990 · ~6 billion km", 24, H - 26, 14, "rgba(219,234,254,.85)");
      text(ctx, p.zoom.toFixed(1) + "×", W - 24, 34, 20, "#dbeafe", "right", 800);
    },
    status: function (s, p) {
      return p.zoom < 2
        ? "This is a cropped close-up of the hero photograph. Drag back to <strong>1×</strong> for the whole frame, or press <strong>Play</strong> to zoom further."
        : "<strong>" + p.zoom.toFixed(1) + "× zoom.</strong> Still just one faint point of light — " +
          "everyone you know lives on it. Image: NASA/JPL-Caltech (PIA23645).";
    }
  };

  /* ================= Embedded IoT: sensor → app packet journey ================= */
  var embeddedIot = {
    title: "From sensor to phone: one IoT packet's journey", kicker: "Embedded systems & IoT",
    tickMs: 120, /* 0.2 of a hop per tick ≈ 2.4 s per packet, incl. dwell on the app */
    desc: "A temperature reading is sampled, decided on, forwarded, stored and finally shown " +
      "on a phone. Raise the temperature past the threshold and watch the packet turn into an alert.",
    fallback: "An IoT system is a relay race with five runners. (1) Sensor — a temperature sensor " +
      "(for example a DHT22) turns the physical world into a number, say 33.0 °C. That number is " +
      "sampled once: if the room cools while the packet travels, the packet still carries the old " +
      "reading. (2) Microcontroller — a small computer on a chip (for example an ESP32) reads the " +
      "sensor over wires (GPIO/I2C), applies the alert rule locally (alert if temperature is above " +
      "the threshold) and can light an LED or sound a buzzer instantly, with no internet needed. " +
      "(3) Gateway — the reading leaves the device over Wi-Fi, usually as a small MQTT message; a " +
      "gateway forwards traffic from devices that cannot reach the internet themselves. " +
      "(4) Cloud — a server stores every reading with a timestamp and can run the same threshold " +
      "rule again, keep history, and decide who to notify. (5) App — your phone shows the latest " +
      "value, or an alert if the threshold was crossed. Try it: drag on the canvas (or use the " +
      "slider) to change the room temperature, move the alert threshold, then press Play or step " +
      "with the Next button / arrow keys and follow one packet from sensor to app.",
    sliders: [
      { id:"temp", label:"Room temperature", min:15, max:40, step:0.5, value:33,
        fmt:function(v){ return v.toFixed(1) + " °C"; } },
      { id:"threshold", label:"Alert if temp above", min:20, max:38, step:0.5, value:30,
        fmt:function(v){ return "> " + v.toFixed(1) + " °C"; } }],
    NODES: [
      { name:"Sensor",          sub:"e.g. DHT22",      link:"" },
      { name:"Microcontroller", sub:"e.g. ESP32",      link:"GPIO/I²C" },
      { name:"Gateway",         sub:"Wi-Fi router",    link:"Wi-Fi·MQTT" },
      { name:"Cloud",           sub:"store + rule",    link:"MQTT/HTTPS" },
      { name:"App",             sub:"your phone",      link:"push" }],
    CX: [95, 267, 440, 612, 785], /* node centre x positions, canvas is 880×520 */
    init: function (s) {
      s.pos = 0;            /* 0..4 node index, fractional while travelling; >4 = dwell on app */
      s.packetId = 1;
      s.reading = 33;       /* sampled °C carried by the packet; matches temp slider default.
                               While pos===0 it re-syncs to the live slider (see draw). */
      s.delivered = false;  /* has this packet reached the app yet? */
      s.history = [];       /* delivered readings {id, temp, alert}, last 12 kept */
      s.alerts = 0;
    },
    alert: function (s, p) { return s.reading > p.threshold; },
    deliver: function (s, p) {
      if (s.delivered) return;
      s.delivered = true;
      var a = embeddedIot.alert(s, p);
      s.history.push({ id:s.packetId, temp:s.reading, alert:a });
      if (s.history.length > 12) s.history.shift();
      if (a) s.alerts++;
    },
    undeliver: function (s) { /* stepping back off the app un-delivers the packet */
      if (!s.delivered) return;
      s.delivered = false;
      var last = s.history[s.history.length - 1];
      if (last && last.id === s.packetId) { s.history.pop(); if (last.alert) s.alerts--; }
    },
    step: function (s, p) {
      if (s.pos === 0) s.reading = p.temp; /* sample at the moment the packet leaves */
      s.pos = Math.round((s.pos + 0.2) * 10) / 10;
      if (s.pos >= 4) embeddedIot.deliver(s, p);
      if (s.pos > 4.8) { /* dwell finished: next packet starts at the sensor */
        s.pos = 0; s.packetId++; s.delivered = false; s.reading = p.temp;
      }
    },
    back: function (s) {
      s.pos = Math.max(0, Math.round((s.pos - 0.2) * 10) / 10);
      if (s.pos < 4) embeddedIot.undeliver(s);
    },
    pointer: function (s, p, x, y, setParam) { /* drag / touch-scrub = room temperature */
      setParam("temp", 15 + x * 25);
    },
    draw: function (ctx, W, H, s, p, C) {
      if (s.pos === 0) s.reading = p.temp; /* not sampled yet: packet shows live temperature */
      var alert = embeddedIot.alert(s, p), cy = 205, cw = 140, ch = 168;
      var leg = clamp(Math.floor(s.pos), 0, 3), frac = clamp(s.pos - leg, 0, 1);
      var atNode = s.pos >= 4 ? 4 : (frac === 0 ? leg : -1);

      /* stage banner */
      var stages = ["1 · Sensor samples the room", "2 · Microcontroller decides",
        "3 · Gateway forwards the packet", "4 · Cloud stores & checks the rule",
        "5 · App shows the result"];
      text(ctx, stages[s.pos >= 4 ? 4 : Math.round(s.pos)], 30, 36, 17, C.deep, "left", 750);
      text(ctx, "packet #" + s.packetId, 850, 36, 14, C.faint, "right", 700);

      /* links + protocol labels (behind the cards) */
      for (var i = 0; i < 4; i++) {
        var x1 = embeddedIot.CX[i], x2 = embeddedIot.CX[i + 1];
        var hot = s.pos > i && s.pos < i + 1;
        ctx.strokeStyle = hot ? (alert ? C.coral : C.teal) : C.line;
        ctx.lineWidth = hot ? 3.5 : 2; ctx.setLineDash(hot ? [] : [5, 5]);
        ctx.beginPath(); ctx.moveTo(x1, cy); ctx.lineTo(x2, cy); ctx.stroke(); ctx.setLineDash([]);
        text(ctx, embeddedIot.NODES[i + 1].link, (x1 + x2) / 2, cy + 104, 11, C.faint, "center", 650);
        text(ctx, "›", (x1 + x2) / 2, cy - 104, 20, hot ? C.teal : C.faint, "center", 700);
      }

      /* node cards */
      embeddedIot.NODES.forEach(function (node, i) {
        var x = embeddedIot.CX[i] - cw / 2, y = cy - ch / 2;
        var active = i === atNode || (atNode < 0 && (i === leg || i === leg + 1));
        ctx.fillStyle = C.card; roundRect(ctx, x, y, cw, ch, 14); ctx.fill();
        ctx.strokeStyle = i === atNode ? C.gold : active ? C.teal : C.line;
        ctx.lineWidth = i === atNode ? 3.5 : active ? 2.5 : 1.5;
        roundRect(ctx, x, y, cw, ch, 14); ctx.stroke();
        embeddedIot.icon(ctx, i, embeddedIot.CX[i], cy - 38, C, s, p, alert);
        text(ctx, node.name, embeddedIot.CX[i], cy + 22, 14.5, C.ink, "center", 750);
        text(ctx, node.sub, embeddedIot.CX[i], cy + 44, 11.5, C.faint, "center", 600);
        var foot = embeddedIot.foot(s, p, i, alert);
        text(ctx, foot[0], embeddedIot.CX[i], cy + 68, 13, foot[1] ? C.coral : C.teal, "center", 700);
      });

      /* the packet: hops in a shallow arc between node centres */
      var px = s.pos >= 4 ? embeddedIot.CX[4]
        : embeddedIot.CX[leg] + (embeddedIot.CX[leg + 1] - embeddedIot.CX[leg]) * frac;
      var py = cy - 104 - Math.sin(frac * Math.PI) * 18; /* clears banner above, cards below */
      ctx.fillStyle = C.soft; roundRect(ctx, px - 52, py - 34, 104, 24, 12); ctx.fill();
      text(ctx, "#" + s.packetId + " · " + s.reading.toFixed(1) + " °C", px, py - 22, 12.5, C.ink, "center", 700);
      ctx.beginPath(); ctx.arc(px, py, 17, 0, 6.283);
      ctx.fillStyle = alert ? C.coral : C.teal; ctx.fill();
      ctx.strokeStyle = C.card; ctx.lineWidth = 2.5; ctx.stroke();
      text(ctx, Math.round(s.reading) + "°", px, py, 13, "#ffffff", "center", 800);
      ctx.strokeStyle = alert ? C.coral : C.teal; ctx.lineWidth = 1.5; ctx.setLineDash([3, 4]);
      ctx.beginPath(); ctx.moveTo(px, py + 19); ctx.lineTo(px, cy - ch / 2 - 4); ctx.stroke(); ctx.setLineDash([]);

      embeddedIot.panels(ctx, s, p, C, alert);
    },
    foot: function (s, p, i, alert) { /* [label, isAlertColoured] under each node name */
      var last = s.history[s.history.length - 1];
      switch (i) {
        case 0: return [p.temp.toFixed(1) + " °C now", p.temp > p.threshold];
        case 1: return s.pos < 1 ? ["waiting…", false]
          : alert ? ["LED on · ALERT", true] : ["LED off · normal", false];
        case 2: return s.pos < 2 ? ["waiting…", false] : ["forwarded ✓", false];
        case 3: return s.pos < 3 ? ["waiting…", false]
          : alert ? ["rule fired", true] : ["stored ✓", false];
        default: return s.pos >= 4 ? (alert ? ["⚠ ALERT", true] : ["✓ all normal", false])
          : last ? ["last: " + last.temp.toFixed(1) + " °C", last.alert] : ["no data yet", false];
      }
    },
    icon: function (ctx, i, x, y, C, s, p, alert) {
      ctx.strokeStyle = C.teal; ctx.fillStyle = C.teal; ctx.lineWidth = 2.5;
      if (i === 0) { /* thermometer */
        ctx.beginPath(); ctx.arc(x, y + 16, 10, 0, 6.283); ctx.stroke();
        roundRect(ctx, x - 5, y - 26, 10, 38, 5); ctx.stroke();
        var h = 8 + (p.temp - 15) / 25 * 30;
        ctx.fillStyle = p.temp > p.threshold ? C.coral : C.teal;
        ctx.beginPath(); ctx.arc(x, y + 16, 6, 0, 6.283); ctx.fill();
        ctx.fillRect(x - 2.5, y + 14 - h, 5, h);
      } else if (i === 1) { /* chip + LED */
        roundRect(ctx, x - 24, y - 24, 48, 48, 7); ctx.stroke();
        for (var k = -1; k <= 1; k++) {
          ctx.beginPath();
          ctx.moveTo(x + k * 14, y - 24); ctx.lineTo(x + k * 14, y - 34);
          ctx.moveTo(x + k * 14, y + 24); ctx.lineTo(x + k * 14, y + 34);
          ctx.moveTo(x - 24, y + k * 14); ctx.lineTo(x - 34, y + k * 14);
          ctx.moveTo(x + 24, y + k * 14); ctx.lineTo(x + 34, y + k * 14); ctx.stroke();
        }
        ctx.beginPath(); ctx.arc(x, y, 8, 0, 6.283);
        ctx.fillStyle = s.pos >= 1 && alert ? C.coral : C.soft; ctx.fill();
        ctx.strokeStyle = s.pos >= 1 && alert ? C.coral : C.teal; ctx.stroke();
      } else if (i === 2) { /* gateway: wifi arcs over a box */
        roundRect(ctx, x - 26, y + 8, 52, 20, 6); ctx.stroke();
        [12, 22, 32].forEach(function (r) {
          ctx.beginPath(); ctx.arc(x, y + 6, r, -2.35, -0.79); ctx.stroke(); });
        ctx.beginPath(); ctx.arc(x, y + 6, 3.5, 0, 6.283); ctx.fill();
      } else if (i === 3) { /* cloud */
        ctx.beginPath();
        ctx.arc(x - 18, y + 8, 15, 0, 6.283); ctx.arc(x + 2, y - 6, 20, 0, 6.283);
        ctx.arc(x + 20, y + 8, 14, 0, 6.283); ctx.fillStyle = C.soft; ctx.fill(); ctx.stroke();
      } else { /* phone */
        roundRect(ctx, x - 17, y - 30, 34, 60, 8); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(x - 7, y + 21); ctx.lineTo(x + 7, y + 21); ctx.stroke();
        if (s.pos >= 4) {
          ctx.fillStyle = alert ? C.coral : C.teal;
          roundRect(ctx, x - 12, y - 22, 24, 15, 4); ctx.fill();
          text(ctx, alert ? "!" : "✓", x, y - 14, 12, "#ffffff", "center", 800);
        }
      }
    },
    panels: function (ctx, s, p, C, alert) {
      /* left: sampled temperature vs threshold, 15–40 °C scale */
      var bx = 30, bw = 400, by = 392;
      text(ctx, "Packet temperature vs alert threshold", bx, by - 34, 13, C.faint);
      ctx.fillStyle = C.soft; roundRect(ctx, bx, by - 12, bw, 18, 9); ctx.fill();
      ctx.fillStyle = alert ? C.coral : C.teal;
      roundRect(ctx, bx, by - 12, bw * (s.reading - 15) / 25, 18, 9); ctx.fill();
      var tx = bx + bw * (p.threshold - 15) / 25;
      ctx.strokeStyle = C.gold; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(tx, by - 20); ctx.lineTo(tx, by + 14); ctx.stroke();
      text(ctx, "threshold " + p.threshold.toFixed(1) + " °C", tx, by + 30, 12, C.gold, "center", 700);
      text(ctx, "15°", bx, by + 30, 11.5, C.faint);
      text(ctx, "40°", bx + bw, by + 30, 11.5, C.faint, "right");
      text(ctx, s.pos === 0 ? "live — drag canvas or slider, then Play"
             : "sampled at the sensor; room is now " + p.temp.toFixed(1) + " °C",
           bx, by + 58, 12.5, C.faint);

      /* right: delivered-reading history with threshold line */
      var hx = 470, hw = 380, hy = 358, hh = 84;
      text(ctx, "Delivered readings (" + s.history.length + " shown · " + s.alerts + " alerts)",
           hx, hy - 14, 13, C.faint);
      ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(hx, hy, hw, hh);
      var ty = hy + hh - (p.threshold - 15) / 25 * hh;
      ctx.strokeStyle = C.gold; ctx.setLineDash([5, 5]);
      ctx.beginPath(); ctx.moveTo(hx, ty); ctx.lineTo(hx + hw, ty); ctx.stroke(); ctx.setLineDash([]);
      if (!s.history.length) {
        text(ctx, "Nothing delivered yet — press Play and follow the packet.",
             hx + hw / 2, hy + hh / 2, 13, C.faint, "center", 600);
      } else {
        s.history.forEach(function (r, i) {
          var x = hx + 24 + i * (hw - 48) / 11, y = hy + hh - (r.temp - 15) / 25 * hh;
          if (i) { var q = s.history[i - 1];
            ctx.strokeStyle = C.teal; ctx.lineWidth = 2; ctx.beginPath();
            ctx.moveTo(hx + 24 + (i - 1) * (hw - 48) / 11, hy + hh - (q.temp - 15) / 25 * hh);
            ctx.lineTo(x, y); ctx.stroke(); }
          ctx.beginPath(); ctx.arc(x, y, 5, 0, 6.283);
          ctx.fillStyle = r.alert ? C.coral : C.teal; ctx.fill();
        });
      }
      text(ctx, "gold dashed line = threshold · red dot = alert sent", hx, hy + hh + 24, 12, C.faint);
    },
    status: function (s, p) {
      if (s.pos === 0) s.reading = p.temp;
      var alert = embeddedIot.alert(s, p), t = s.reading.toFixed(1), th = p.threshold.toFixed(1);
      var verdict = alert
        ? "<strong>" + t + " °C is above the " + th + " °C threshold — this packet is an alert.</strong>"
        : "<strong>" + t + " °C is at or below the " + th + " °C threshold — a normal reading.</strong>";
      if (s.pos === 0)
        return "<strong>Sensor.</strong> The room is " + t + " °C. Press <strong>Play</strong> (or Next) " +
          "to sample it and send packet #" + s.packetId + " on its way. Drag on the canvas to change the temperature.";
      if (s.pos < 1)
        return "<strong>Sensor → microcontroller</strong> over wires (GPIO/I²C). The packet now carries a " +
          "fixed snapshot: " + t + " °C, whatever the room does next.";
      if (s.pos < 2)
        return "<strong>Microcontroller.</strong> It applies the rule locally — no internet needed. " + verdict +
          (alert ? " The LED lights immediately." : "");
      if (s.pos < 3)
        return "<strong>Gateway.</strong> The reading leaves over Wi-Fi as a small MQTT message, " +
          "forwarded towards the internet.";
      if (s.pos < 4)
        return "<strong>Cloud.</strong> The server stores " + t + " °C with a timestamp and re-checks the rule. " +
          verdict;
      return "<strong>App.</strong> Packet #" + s.packetId + " delivered: " +
        (alert ? "the phone shows an <strong>ALERT</strong>." : "the phone shows <strong>all normal</strong>.") +
        " Next packet samples the room again — change the temperature or threshold and compare.";
    }
  };


  /* ================= XAI: feature contributions (loan decision) ================= */
  var xai = {
    title: "Why did the model say that?", kicker: "Explainable AI",
    tickMs: 1400,
    desc: "Drag the sliders and watch each feature push the loan-approval score up or down — that push is the explanation.",
    fallback: "A loan model starts from a base approval score of 0.55. Income stability adds up to " +
      "+0.25, existing debt subtracts up to 0.45, and credit history adds up to +0.20. The final " +
      "score is the base plus all three contributions, and the decision flips at 0.50. An explanation " +
      "is exactly this list of pushes: it tells you which features mattered, in which direction, and " +
      "by how much — instead of only showing the final verdict.",
    sliders: [
      { id:"income", label:"Income stability", min:0, max:1, step:0.05, value:0.6, fmt:function(v){return Math.round(v*100)+"%";} },
      { id:"debt", label:"Existing debt", min:0, max:1, step:0.05, value:0.8, fmt:function(v){return Math.round(v*100)+"%";} },
      { id:"history", label:"Credit history", min:0, max:1, step:0.05, value:0.5, fmt:function(v){return Math.round(v*100)+"%";} }],
    init: function (s) { s.focus = 0; },
    parts: function (p) {
      return [
        { name:"Income stability", v: 0.25 * p.income },
        { name:"Existing debt", v: -0.45 * p.debt },
        { name:"Credit history", v: 0.20 * p.history }];
    },
    score: function (p) {
      var t = 0.55; xai.parts(p).forEach(function (x) { t += x.v; });
      return clamp(t, 0.02, 0.98);
    },
    step: function (s) { s.focus = (s.focus + 1) % 4; },
    back: function (s) { s.focus = (s.focus + 3) % 4; },
    draw: function (ctx, W, H, s, p, C) {
      var parts = xai.parts(p), score = xai.score(p), approved = score >= 0.5;
      text(ctx, "Loan model — explanation", 46, 40, 20, C.deep, "left", 800);
      text(ctx, "Base score 0.55", 46, 74, 15, C.faint);
      var y = 130;
      parts.forEach(function (part, i) {
        var hot = s.focus === i + 1;
        if (hot) { ctx.fillStyle = C.soft; roundRect(ctx, 36, y - 34, 560, 78, 14); ctx.fill(); }
        text(ctx, part.name, 56, y - 8, 17, C.ink, "left", hot ? 800 : 600);
        var bw = Math.abs(part.v) / 0.45 * 300, x0 = 330;
        ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(x0, y + 18); ctx.lineTo(x0, y + 44); ctx.stroke();
        ctx.fillStyle = part.v >= 0 ? C.teal : C.coral;
        roundRect(ctx, part.v >= 0 ? x0 : x0 - bw, y + 22, Math.max(bw, 4), 18, 9); ctx.fill();
        text(ctx, (part.v >= 0 ? "+" : "−") + Math.abs(part.v).toFixed(2),
          part.v >= 0 ? x0 + bw + 14 : x0 - bw - 14, y + 32, 17,
          part.v >= 0 ? C.teal : C.coral, part.v >= 0 ? "left" : "right", 800);
        y += 92;
      });
      /* verdict card */
      ctx.fillStyle = C.card; ctx.strokeStyle = C.line;
      roundRect(ctx, 640, 110, 200, 300, 20); ctx.fill(); ctx.stroke();
      text(ctx, "SCORE", 740, 150, 14, C.faint, "center", 800);
      text(ctx, score.toFixed(2), 740, 205, 52, approved ? C.teal : C.coral, "center", 800);
      ctx.fillStyle = approved ? C.teal : C.coral;
      roundRect(ctx, 665, 250, 150, 48, 24); ctx.fill();
      text(ctx, approved ? "APPROVED" : "REJECTED", 740, 275, 18, "#ffffff", "center", 800);
      text(ctx, "threshold 0.50", 740, 335, 14, C.faint, "center");
      text(ctx, "0.55 " + parts.map(function (x) {
        return (x.v >= 0 ? "+ " : "− ") + Math.abs(x.v).toFixed(2);
      }).join(" ") + " = " + score.toFixed(2), 740, 375, 15, C.ink, "center", 700);
      text(ctx, s.focus === 0 ? "Press Next to inspect each reason, or drag a slider."
        : "Reason " + s.focus + " of 3: " + parts[s.focus - 1].name + " pushes the score " +
          (parts[s.focus - 1].v >= 0 ? "up" : "down") + " by " +
          Math.abs(parts[s.focus - 1].v).toFixed(2) + ".",
        46, H - 34, 16, C.deep, "left", 700);
    },
    status: function (s, p) {
      var score = xai.score(p), parts = xai.parts(p).slice()
        .sort(function (a, b) { return Math.abs(b.v) - Math.abs(a.v); });
      return "Score <strong>" + score.toFixed(2) + "</strong> — " +
        (score >= 0.5 ? "approved" : "rejected") + ". Biggest reason: <strong>" +
        parts[0].name + "</strong> (" + (parts[0].v >= 0 ? "+" : "−") +
        Math.abs(parts[0].v).toFixed(2) + "). That ranked list of pushes is the explanation.";
    }
  };

/* LearnWithAbid — U-Net encoder–decoder simulation. Vanilla JS, zero dependencies.
 *
 * Two ways to use this snippet:
 *  1) Inside assets/js/simulations.js: paste the whole snippet before the SIMS
 *     registry and add  unet: unet  to it. Then <div data-sim="unet"></div>
 *     gets the host shell (controls, keyboard, reduced-motion handling).
 *     Helper names are prefixed (unetText, …) so nothing collides.
 *  2) Standalone: load this file and call unet(el) on a container element.
 *     It builds its own Play/Pause/Prev/Next/Reset controls, stage slider,
 *     keyboard support (Space · → · ← · R), a static first frame with no
 *     autoplay under prefers-reduced-motion, and a text fallback.
 *
 * The walk: 256 → 128 → 64 → 32 → 16 (bottleneck) → 32 → 64 → 128 → 256,
 * with each skip connection lighting up when its decoder level is reached.
 * Shapes assume padded 3×3 convolutions (size kept, channels doubled);
 * the original 2015 paper used unpadded convolutions, so its 572×572 input
 * produced a smaller 388×388 mask. */

function unetClamp(v, a, b) { return Math.min(b, Math.max(a, v)); }
function unetPalette() {
  var dark = typeof document !== "undefined" &&
    document.documentElement.dataset.theme === "dark";
  return dark
    ? { ink:"#edf3ef", faint:"#8ba098", line:"#2a443f", teal:"#2dd4bf", deep:"#99f6e4",
        gold:"#e3b45c", coral:"#fb923c", card:"#152824", soft:"rgba(45,212,191,.16)" }
    : { ink:"#182420", faint:"#7c8a84", line:"#ddd3bd", teal:"#0f766e", deep:"#0b3d3a",
        gold:"#b8862b", coral:"#c2410c", card:"#fffdf7", soft:"rgba(15,118,110,.13)" };
}
function unetText(ctx, s, x, y, size, color, align, weight) {
  ctx.fillStyle = color; ctx.textAlign = align || "left"; ctx.textBaseline = "middle";
  ctx.font = (weight || 600) + " " + size + "px Inter, system-ui, sans-serif";
  ctx.fillText(s, x, y);
}
function unetRoundRect(ctx, x, y, w, h, r) {
  ctx.beginPath(); ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}
function unetArrow(ctx, x1, y1, x2, y2, color, width, dashed) {
  var a = Math.atan2(y2 - y1, x2 - x1);
  ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = width;
  ctx.setLineDash(dashed ? [5, 5] : []);
  ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  ctx.setLineDash([]);
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - 9 * Math.cos(a - 0.42), y2 - 9 * Math.sin(a - 0.42));
  ctx.lineTo(x2 - 9 * Math.cos(a + 0.42), y2 - 9 * Math.sin(a + 0.42));
  ctx.closePath(); ctx.fill();
}

function unet(el) {
  /* Standalone mount (registry use goes through the properties below). */
  if (!el || el.dataset.lwaMounted) return null;
  el.dataset.lwaMounted = "1";
  el.classList.add("lwa-sim");
  var REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var state = { seed: 1, stage: 0 }, params = { stage: 0 };
  unet.init(state);

  el.innerHTML =
    '<div class="lwa-sim__head"><div><div class="lwa-sim__kicker">' + unet.kicker +
    ' · interactive</div><h3 class="lwa-sim__title">' +
    (el.dataset.title || unet.title) + '</h3></div></div>' +
    '<div class="lwa-sim__stage"><canvas width="880" height="520" tabindex="0" role="img"></canvas></div>' +
    '<div class="lwa-sim__controls">' +
      '<button type="button" class="lwa-sim__btn" data-act="play" aria-pressed="false">▶ Play</button>' +
      '<button type="button" class="lwa-sim__btn lwa-sim__btn--ghost" data-act="prev">◂ Prev</button>' +
      '<button type="button" class="lwa-sim__btn lwa-sim__btn--ghost" data-act="step">Next ▸</button>' +
      '<button type="button" class="lwa-sim__btn lwa-sim__btn--ghost" data-act="reset">↺ Reset</button>' +
      '<label class="lwa-sim__slider">Stage <output data-out="stage"></output>' +
        '<input type="range" data-slider="stage" min="0" max="' + (unet.STAGES.length - 1) +
        '" step="1" value="0" aria-label="Stage"></label>' +
    '</div>' +
    '<p class="lwa-sim__status" role="status" aria-live="polite"></p>' +
    '<p class="lwa-sim__hint">Keyboard: Space play/pause · → next step · ← previous step · R reset. Drag on the canvas to scrub.' +
    (REDUCED ? " Reduced motion is on, so nothing animates until you press Play." : "") + '</p>' +
    '<details><summary>What this shows (text version)</summary><p>' + unet.fallback + '</p></details>' +
    '<noscript><p class="lwa-sim__status">' + unet.fallback + '</p></noscript>';

  var canvas = el.querySelector("canvas"), ctx = canvas.getContext("2d");
  var statusEl = el.querySelector(".lwa-sim__status");
  var playBtn = el.querySelector('[data-act="play"]');
  var slider = el.querySelector('[data-slider="stage"]');
  var out = el.querySelector('[data-out="stage"]');
  var timer = null;

  function setParam(id, v) {
    if (id !== "stage") return;
    params.stage = unetClamp(Math.round(v), 0, unet.STAGES.length - 1);
    slider.value = params.stage;
    draw();
  }
  function draw() {
    var dpr = Math.min(2, window.devicePixelRatio || 1);
    var w = canvas.clientWidth || 880, h = w * 520 / 880;
    if (canvas.width !== Math.round(w * dpr)) {
      canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(canvas.width / 880, 0, 0, canvas.width / 880, 0, 0);
    ctx.clearRect(0, 0, 880, 520);
    unet.draw(ctx, 880, 520, state, params, unetPalette());
    statusEl.innerHTML = unet.status(state, params);
    out.textContent = unet.sliders[0].fmt(params.stage);
    canvas.setAttribute("aria-label", unet.title + ". " + statusEl.textContent);
  }
  function setPlaying(on) {
    if (on && !timer) {
      if (params.stage >= unet.STAGES.length - 1) setParam("stage", 0);
      timer = setInterval(function () {
        if (params.stage >= unet.STAGES.length - 1) { setPlaying(false); return; }
        unet.step(state, params, setParam);
        if (params.stage >= unet.STAGES.length - 1) setPlaying(false);
      }, unet.tickMs);
    } else if (!on && timer) { clearInterval(timer); timer = null; }
    playBtn.textContent = timer ? "❚❚ Pause" : "▶ Play";
    playBtn.setAttribute("aria-pressed", String(!!timer));
  }
  function reset() { setPlaying(false); unet.init(state); setParam("stage", 0); }

  playBtn.addEventListener("click", function () { setPlaying(!timer); });
  el.querySelector('[data-act="step"]').addEventListener("click", function () {
    setPlaying(false); unet.step(state, params, setParam); });
  el.querySelector('[data-act="prev"]').addEventListener("click", function () {
    setPlaying(false); unet.back(state, params, setParam); });
  el.querySelector('[data-act="reset"]').addEventListener("click", reset);
  slider.addEventListener("input", function () {
    setPlaying(false); setParam("stage", parseFloat(slider.value)); });
  canvas.addEventListener("keydown", function (e) {
    if (e.key === " " || e.key.toLowerCase() === "k") { e.preventDefault(); playBtn.click(); }
    else if (e.key === "ArrowRight") { e.preventDefault(); setPlaying(false); unet.step(state, params, setParam); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); setPlaying(false); unet.back(state, params, setParam); }
    else if (e.key.toLowerCase() === "r") { e.preventDefault(); reset(); }
  });
  var dragging = false;
  function pointer(e) {
    var r = canvas.getBoundingClientRect();
    unet.pointer(state, params, (e.clientX - r.left) / r.width,
                 (e.clientY - r.top) / r.height, setParam);
  }
  canvas.addEventListener("pointerdown", function (e) {
    dragging = true; canvas.setPointerCapture(e.pointerId);
    setPlaying(false); pointer(e); });
  canvas.addEventListener("pointermove", function (e) { if (dragging) pointer(e); });
  canvas.addEventListener("pointerup", function () { dragging = false; });
  canvas.addEventListener("pointercancel", function () { dragging = false; });
  document.addEventListener("visibilitychange", function () {
    if (document.hidden) setPlaying(false); });
  if ("ResizeObserver" in window) new ResizeObserver(draw).observe(canvas);
  addEventListener("resize", draw, { passive: true });

  draw(); /* static first frame always (reduced-motion safe, no autoplay) */
  var api = { play: function () { setPlaying(true); },
              pause: function () { setPlaying(false); },
              step: function () { unet.step(state, params, setParam); },
              back: function () { unet.back(state, params, setParam); },
              reset: reset, state: state, params: params };
  el._lwaSim = api;
  return api;
}

/* ---- SIMS-registry interface (same shape as backprop/vit/sql/…) ---- */
unet.title = "U-Net: shrink, then expand — with shortcuts";
unet.kicker = "Image segmentation";
unet.tickMs = 1500;
unet.desc = "Walk one 256×256 image down the encoder to a 16×16 bottleneck and back up " +
  "the decoder, watching each skip connection carry fine detail across the U.";
unet.fallback = "A U-Net labels every pixel. The encoder (left side of the U) repeatedly " +
  "applies convolutions and 2×2 max pooling: the feature map shrinks 256×256 → 128×128 → " +
  "64×64 → 32×32 → 16×16 while channels double (64 → 128 → 256 → 512 → 1024), trading " +
  "precise position for context about what is in the image. The decoder (right side) " +
  "upsamples back 16 → 32 → 64 → 128 → 256. Pooling threw away exact boundaries, so at " +
  "each level a skip connection copies the encoder feature map of the same size across and " +
  "concatenates it with the upsampled decoder features — context from below, detail from " +
  "the skip. A final 1×1 convolution turns the 256×256×64 result into one score per class " +
  "per pixel: the segmentation mask. (Shapes here assume padded convolutions; the original " +
  "2015 network used unpadded convolutions, so its output was smaller than its input.) " +
  "Use Next/Prev or the Stage slider to walk the eleven stages.";
unet.sliders = [
  { id: "stage", label: "Stage", min: 0, max: 10, step: 1, value: 0,
    fmt: function (v) {
      var s = unet.STAGES[unetClamp(Math.round(v), 0, unet.STAGES.length - 1)];
      return (Math.round(v) + 1) + " / " + unet.STAGES.length + " · " + s.size + "×" + s.size;
    } }];
/* kind: input | enc | bottle | dec | output.  skipFrom = encoder stage index
   whose feature map this decoder stage concatenates. */
unet.STAGES = [
  { name: "Input image",        size: 256, ch: 3,    kind: "input" },
  { name: "Encoder 1 · conv",   size: 256, ch: 64,   kind: "enc" },
  { name: "Encoder 2 · conv",   size: 128, ch: 128,  kind: "enc" },
  { name: "Encoder 3 · conv",   size: 64,  ch: 256,  kind: "enc" },
  { name: "Encoder 4 · conv",   size: 32,  ch: 512,  kind: "enc" },
  { name: "Bottleneck · conv",  size: 16,  ch: 1024, kind: "bottle" },
  { name: "Decoder 4 · concat", size: 32,  ch: 512,  kind: "dec", skipFrom: 4 },
  { name: "Decoder 3 · concat", size: 64,  ch: 256,  kind: "dec", skipFrom: 3 },
  { name: "Decoder 2 · concat", size: 128, ch: 128,  kind: "dec", skipFrom: 2 },
  { name: "Decoder 1 · concat", size: 256, ch: 64,   kind: "dec", skipFrom: 1 },
  { name: "Output mask",        size: 256, ch: 0,    kind: "output" }
];
unet.init = function (s) { s.stage = 0; };
unet.stageOf = function (p) {
  return unetClamp(Math.round(p && p.stage || 0), 0, unet.STAGES.length - 1);
};
unet.step = function (s, p, setParam) {
  var n = (unet.stageOf(p) + 1) % unet.STAGES.length;
  s.stage = n; if (setParam) setParam("stage", n);
};
unet.back = function (s, p, setParam) {
  var n = (unet.stageOf(p) - 1 + unet.STAGES.length) % unet.STAGES.length;
  s.stage = n; if (setParam) setParam("stage", n);
};
unet.pointer = function (s, p, x, y, setParam) { /* drag = scrub stages */
  if (setParam) setParam("stage", Math.round(unetClamp(x, 0, 1) * (unet.STAGES.length - 1)));
};
unet.numbers = function (stage) {
  var s = unet.STAGES[stage];
  switch (s.kind) {
    case "input":
      return ["Input: 256×256×3 — one RGB image, one label wanted per pixel",
              "Goal: a 256×256 mask, same size as the input. Press Next →"];
    case "enc": {
      var next = unet.STAGES[stage + 1];
      return ["Conv keeps size, doubles channels:  " + s.size + "×" + s.size + "×" + s.ch +
              "   (saved for the skip connection)",
              "Then 2×2 max pool halves it:  " + s.size + " → " + next.size +
              "   ·   position detail is lost here — the skip keeps a copy"];
    }
    case "bottle":
      return ["Bottleneck: 16×16×1024 — smallest map, widest channels",
              "Each of the 256 positions now summarises a large patch: context, not detail"];
    case "dec": {
      var enc = unet.STAGES[s.skipFrom], prev = unet.STAGES[stage - 1];
      return ["Upsample " + prev.size + " → " + s.size + " (" + prev.ch + " → " + s.ch +
              " ch), then CONCAT the skip: " + s.ch + " + " + enc.ch + " = " + (s.ch + enc.ch) + " ch",
              "Conv mixes them back to " + s.size + "×" + s.size + "×" + s.ch +
              "   ·   context from below + boundaries from the skip"];
    }
    default:
      return ["1×1 conv: 256×256×64 → 256×256×k  (k = number of classes)",
              "Argmax over k at every pixel = the segmentation mask, full resolution again"];
  }
};
unet.status = function (s, p) {
  var stage = unet.stageOf(p), st = unet.STAGES[stage];
  var lead = [
    "<strong>Input.</strong> One 256×256 image in; the answer must be a label for every pixel, so the output has to come back to 256×256.",
    "<strong>Encoder 1.</strong> Convolutions find edges and textures at full resolution. This 256×256×64 map is saved — watch its skip line.",
    "<strong>Encoder 2.</strong> Pooling halved the map to 128×128; channels doubled to 128. Bigger receptive field, blurrier positions.",
    "<strong>Encoder 3.</strong> 64×64×256. The network now sees shapes and parts rather than pixels.",
    "<strong>Encoder 4.</strong> 32×32×512. Almost all exact boundary information is gone from this path — that is what the skips are for.",
    "<strong>Bottleneck.</strong> 16×16×1024: the whole image compressed into 256 positions with rich context. Now turn around.",
    "<strong>Decoder 4 — first skip lights up.</strong> Upsampled context is concatenated with Encoder 4's saved 32×32 features.",
    "<strong>Decoder 3.</strong> 64×64 again, with Encoder 3's finer detail concatenated in.",
    "<strong>Decoder 2.</strong> 128×128: boundaries sharpen as the higher-resolution skips arrive.",
    "<strong>Decoder 1 — last skip.</strong> Back to 256×256, reunited with the full-resolution features from Encoder 1.",
    "<strong>Output mask.</strong> A 1×1 convolution scores every class at every pixel. Same size as the input — that is the point of the U."
  ][stage];
  return lead + " <em>(" + unet.numbers(stage)[0] + ")</em>";
};
unet.draw = function (ctx, W, H, s, p, C) {
  var stage = unet.stageOf(p); s.stage = stage;
  /* geometry: input tile, 9 U blocks (stages 1–9), output tile */
  var blockX = [], i;
  for (i = 0; i < 9; i++) blockX.push(140 + i * 76);
  var levelY = [148, 196, 244, 292, 340, 292, 244, 196, 148]; /* stages 1..9 */
  var heights = { 256: 96, 128: 82, 64: 70, 32: 58, 16: 48 };
  function nodeXY(st) { /* centre of a stage's tile */
    if (st === 0) return [56, 148];
    if (st === 10) return [824, 148];
    return [blockX[st - 1], levelY[st - 1]];
  }
  function tile(st, w, h) {
    var c = nodeXY(st), spec = unet.STAGES[st];
    var active = st === stage, done = st < stage;
    /* stacked sheets = channels (more sheets when wider) */
    var sheets = spec.ch >= 512 ? 3 : spec.ch >= 64 ? 2 : 1;
    for (var k = sheets - 1; k >= 0; k--) {
      ctx.fillStyle = active ? C.soft : C.card;
      ctx.strokeStyle = active ? C.gold : done ? C.teal : C.line;
      ctx.lineWidth = active ? 3.5 : 2;
      ctx.globalAlpha = done || active ? 1 : 0.55;
      unetRoundRect(ctx, c[0] - w / 2 - k * 5, c[1] - h / 2 - k * 5, w, h, 8);
      ctx.fill(); ctx.stroke();
    }
    ctx.globalAlpha = 1;
    unetText(ctx, spec.size + "×" + spec.size, c[0], c[1] - 9, 13.5,
             active ? C.deep : C.ink, "center", 750);
    unetText(ctx, spec.kind === "output" ? "k masks" : spec.ch + " ch",
             c[0], c[1] + 11, 11.5, C.faint, "center", 650);
  }

  /* headings */
  unetText(ctx, unet.STAGES[stage].name, 46, 34, 17, C.deep, "left", 750);
  for (i = 0; i < unet.STAGES.length; i++) {
    ctx.beginPath(); ctx.arc(596 + i * 24, 34, i === stage ? 6 : 4, 0, 6.283);
    ctx.fillStyle = i < stage ? C.teal : i === stage ? C.gold : C.line; ctx.fill();
  }
  unetText(ctx, "ENCODER ↓ shrink", 140, 78, 12, C.faint, "center", 700);
  unetText(ctx, "skip connections →", 444, 78, 12, C.faint, "center", 700);
  unetText(ctx, "DECODER ↑ expand", 748, 78, 12, C.faint, "center", 700);

  /* skip connections (under the tiles): lit when their decoder stage runs */
  for (i = 6; i <= 9; i++) {
    var from = nodeXY(unet.STAGES[i].skipFrom), to = nodeXY(i);
    var lit = stage === i, used = stage > i, saved = stage >= unet.STAGES[i].skipFrom;
    unetArrow(ctx, from[0] + 34, from[1], to[0] - 36, to[1],
              lit ? C.gold : used ? C.teal : saved ? C.teal : C.line,
              lit ? 4 : used ? 2.5 : 1.5, !(lit || used));
    if (lit) unetText(ctx, "concat: copy + join channels", (from[0] + to[0]) / 2,
                      from[1] - 16, 13, C.gold, "center", 750);
  }
  /* main path arrows between consecutive stages */
  var pathLabel = ["conv", "pool ↓", "pool ↓", "pool ↓", "pool ↓",
                   "up ↑", "up ↑", "up ↑", "up ↑", "1×1"];
  for (i = 0; i < 10; i++) {
    var a = nodeXY(i), b = nodeXY(i + 1);
    var aw = i === 0 || i === 9 ? 34 : 30, bw = i === 0 || i === 8 ? 34 : 30;
    var hot = stage === i + 1;
    unetArrow(ctx, a[0] + aw, a[1], b[0] - bw - 2, b[1],
              hot ? C.gold : i < stage ? C.teal : C.line, hot ? 3.5 : 2, false);
    if (hot || i === stage)
      unetText(ctx, pathLabel[i], (a[0] + b[0]) / 2, (a[1] + b[1]) / 2 - 14,
               12, hot ? C.gold : C.faint, "center", 700);
  }

  tile(0, 62, 78);
  for (i = 1; i <= 9; i++) tile(i, 58, heights[unet.STAGES[i].size]);
  tile(10, 62, 78);
  unetText(ctx, "image", 56, 148 + 56, 12, C.faint, "center", 650);
  unetText(ctx, "mask", 824, 148 + 56, 12, C.faint, "center", 650);
  unetText(ctx, "bottleneck", blockX[4], 340 + 42, 12, C.faint, "center", 650);

  /* numbers panel */
  var lines = unet.numbers(stage);
  ctx.fillStyle = C.soft; unetRoundRect(ctx, 46, 428, 788, 72, 12); ctx.fill();
  lines.forEach(function (ln, j) {
    unetText(ctx, ln, 66, 452 + j * 26, 15, C.ink, "left", j ? 600 : 700);
  });
};

/* Standalone export (harmless when pasted into simulations.js). */
if (typeof module !== "undefined" && module.exports) module.exports = unet;
if (typeof window !== "undefined") window.LearnWithAbidUnet = unet;

  var SIMS = { "u-net":unet, backprop:backprop, vit:vit, diffusion:diffusion, sql:sql, logistic:logistic, "pale-blue-dot":pale, "embedded-iot":embeddedIot, xai:xai };

  /* ================= shell: controls, a11y, lifecycle ================= */
  /* Map a blog post to its simulation, so every article gets an animated sim:
     <div data-sim-auto data-category="Databases" data-title="SQL joins"></div> */
  function suggestSim(title, category) {
    var t = ((title || "") + " " + (category || "")).toLowerCase();
    if (/backprop|gradient|neural|perceptron|deep learning/.test(t)) return "backprop";
    if (/u-net|unet|segmentation/.test(t)) return "u-net";
    if (/vision|vit|image|attention|convolution|cnn/.test(t)) return "vit";
    if (/diffusion|generative|gan|denois|stable/.test(t)) return "diffusion";
    if (/explainab|xai|shap|lime|grad-cam|interpretab/.test(t)) return "xai";
    if (/sql|database|query|index|join/.test(t)) return "sql";
    if (/embedded|iot|sensor|microcontroller|esp32|arduino|mqtt|gateway/.test(t)) return "embedded-iot";
      return "logistic"; /* regression / classification / ML basics */
  }
  function mount(el) {
    var type = el.dataset.sim ||
      (el.hasAttribute("data-sim-auto") ? suggestSim(el.dataset.title, el.dataset.category) : null);
    var sim = SIMS[type];
    if (!sim || el.dataset.lwaMounted) return; el.dataset.lwaMounted = "1";
    el.classList.add("lwa-sim");
    var state = { seed: 1234567 }, params = {};
    sim.sliders.forEach(function (sl) { params[sl.id] = sl.value; });
    sim.init(state);

    el.innerHTML =
      '<div class="lwa-sim__head"><div><div class="lwa-sim__kicker">' + sim.kicker +
      ' · interactive</div><h3 class="lwa-sim__title">' + (el.dataset.title || sim.title) +
      '</h3></div></div>' +
      '<div class="lwa-sim__stage"><canvas width="880" height="520" tabindex="0" role="img"></canvas></div>' +
      '<div class="lwa-sim__controls">' +
        '<button type="button" class="lwa-sim__btn" data-act="play" aria-pressed="false">▶ Play</button>' +
        '<button type="button" class="lwa-sim__btn lwa-sim__btn--ghost" data-act="prev">◂ Prev</button>' +
        '<button type="button" class="lwa-sim__btn lwa-sim__btn--ghost" data-act="step">Next ▸</button>' +
        '<button type="button" class="lwa-sim__btn lwa-sim__btn--ghost" data-act="reset">↺ Reset</button>' +
        sim.sliders.map(function (sl) {
          return '<label class="lwa-sim__slider">' + sl.label + ' <output data-out="' + sl.id + '"></output>' +
            '<input type="range" data-slider="' + sl.id + '" min="' + sl.min + '" max="' + sl.max +
            '" step="' + sl.step + '" value="' + sl.value + '" aria-label="' + sl.label + '"></label>';
        }).join("") +
      '</div>' +
      '<p class="lwa-sim__status" role="status" aria-live="polite"></p>' +
      '<p class="lwa-sim__hint">Keyboard: Space play/pause · → next step · ← previous step · R reset. Drag on the canvas to scrub.' +
      (REDUCED ? " Reduced motion is on, so nothing animates until you press Play." : "") + '</p>' +
      '<details><summary>What this shows (text version)</summary><p>' + sim.fallback + '</p></details>' +
      '<noscript><p class="lwa-sim__status">' + sim.fallback + '</p></noscript>';

    var canvas = el.querySelector("canvas"), ctx = canvas.getContext("2d");
    var statusEl = el.querySelector(".lwa-sim__status"), playBtn = el.querySelector('[data-act="play"]');
    var playing = false, raf = null, lastTick = 0, visible = true;

    function setParam(id, v) {
      var sl = sim.sliders.filter(function(x){return x.id===id;})[0]; if (!sl) return;
      params[id] = clamp(v, sl.min, sl.max);
      var input = el.querySelector('[data-slider="' + id + '"]');
      if (input) input.value = params[id];
      syncOutputs();
    }
    function syncOutputs() {
      sim.sliders.forEach(function (sl) {
        var out = el.querySelector('[data-out="' + sl.id + '"]');
        if (out) out.textContent = sl.fmt(params[sl.id]);
      });
    }
    function draw() {
      var dpr = Math.min(2, window.devicePixelRatio || 1);
      var w = canvas.clientWidth || 880, h = w * 520 / 880;
      if (canvas.width !== Math.round(w*dpr)) { canvas.width = Math.round(w*dpr); canvas.height = Math.round(h*dpr); }
      ctx.setTransform(canvas.width/880, 0, 0, canvas.width/880, 0, 0);
      ctx.clearRect(0, 0, 880, 520);
      sim.draw(ctx, 880, 520, state, params, palette());
      statusEl.innerHTML = sim.status(state, params);
      canvas.setAttribute("aria-label", sim.title + ". " + statusEl.textContent);
    }
    function doStep() { sim.step(state, params, setParam); draw(); }
    function doBack() { if (sim.back) { sim.back(state, params, setParam); draw(); } }
    function setPlaying(on) {
      playing = on && visible && !document.hidden;
      playBtn.textContent = playing ? "❚❚ Pause" : "▶ Play";
      playBtn.setAttribute("aria-pressed", String(playing));
      if (playing && !raf) { lastTick = performance.now(); raf = requestAnimationFrame(loop); }
      if (!playing && raf) { cancelAnimationFrame(raf); raf = null; }
    }
    function loop(now) {
      raf = null; if (!playing) return;
      if (now - lastTick > (sim.tickMs || 90)) { lastTick = now;
        if (type === "diffusion" && params.t <= 0) { setPlaying(false); draw(); return; }
        doStep();
      }
      raf = requestAnimationFrame(loop);
    }
    playBtn.addEventListener("click", function () {
      if (!playing && type === "diffusion" && params.t <= 0) setParam("t", 1);
      setPlaying(!playing);
    });
    el.querySelector('[data-act="step"]').addEventListener("click", function(){ setPlaying(false); doStep(); });
    el.querySelector('[data-act="prev"]').addEventListener("click", function(){ setPlaying(false); doBack(); });
    el.querySelector('[data-act="reset"]').addEventListener("click", reset);
    function reset() {
      setPlaying(false); state.seed = (state.seed * 9301 + 49297) % 233280 + 7;
      sim.sliders.forEach(function (sl) { params[sl.id] = sl.value; });
      sim.init(state); syncOutputs();
      el.querySelectorAll("[data-slider]").forEach(function (i) { i.value = params[i.dataset.slider]; });
      draw();
    }
    el.querySelectorAll("[data-slider]").forEach(function (input) {
      input.addEventListener("input", function () {
        params[input.dataset.slider] = parseFloat(input.value); syncOutputs(); draw();
      });
    });
    canvas.addEventListener("keydown", function (e) {
      if (e.key === " " || e.key.toLowerCase() === "k") { e.preventDefault(); playBtn.click(); }
      else if (e.key === "ArrowRight") { e.preventDefault(); setPlaying(false); doStep(); }
      else if (e.key === "ArrowLeft") { e.preventDefault(); setPlaying(false); doBack(); }
      else if (e.key.toLowerCase() === "r") { e.preventDefault(); reset(); }
    });
    var dragging = false;
    function pointer(e) {
      var r = canvas.getBoundingClientRect();
      var x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height;
      if (sim.pointer) sim.pointer(state, params, x, y, setParam);
      else setParam(sim.sliders[0].id,
        sim.sliders[0].min + x * (sim.sliders[0].max - sim.sliders[0].min));
      draw();
    }
    canvas.addEventListener("pointerdown", function (e) {
      dragging = true; canvas.setPointerCapture(e.pointerId); setPlaying(false); pointer(e); });
    canvas.addEventListener("pointermove", function (e) { if (dragging) pointer(e); });
    canvas.addEventListener("pointerup", function () { dragging = false; });
    canvas.addEventListener("pointercancel", function () { dragging = false; });

    if ("IntersectionObserver" in window)
      new IntersectionObserver(function (en) {
        visible = en[0].isIntersecting;
        if (!visible && playing) setPlaying(false);
      }, { threshold: 0.05 }).observe(el);
    document.addEventListener("visibilitychange", function () {
      if (document.hidden && playing) setPlaying(false); });
    if ("ResizeObserver" in window) new ResizeObserver(draw).observe(canvas);
    addEventListener("resize", draw, { passive: true });

    syncOutputs(); draw(); /* static first frame always (reduced-motion safe) */
    if (el.hasAttribute("data-autoplay") && !REDUCED) setPlaying(true);
    if (!sim.back) el.querySelector('[data-act="prev"]').disabled = true;
    el._lwaSim = { play:function(){setPlaying(true);}, pause:function(){setPlaying(false);},
                   step:doStep, reset:reset, state:state, params:params };
  }
  function init(root) {
    (root || document).querySelectorAll("[data-sim], [data-sim-auto]").forEach(mount);
  }
  if (document.readyState === "loading")
    document.addEventListener("DOMContentLoaded", function () { init(); });
  else init();
  window.LearnWithAbidSims = { init: init, mount: mount, types: Object.keys(SIMS), suggestSim: suggestSim };
})();
