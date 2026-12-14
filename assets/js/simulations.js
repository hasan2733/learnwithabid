/* LearnWithAbid interactive simulations — standalone Canvas 2D, zero dependencies.
   Usage: <div data-sim="css|backprop|vit|diffusion|sql|logistic|pale-blue-dot|xai|embedded-iot|dbscan-kmeans"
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

  /* ================= Federated learning (FedAvg across hospitals) ================= */
  var federated = {
    title: "FedAvg: hospitals train together, data stays home", kicker: "Federated learning",
    tickMs: 1400,
    desc: "Step through one federated round: broadcast, local training, upload, weighted averaging.",
    fallback: "One FedAvg round has four moves. (1) Broadcast — the server sends the current " +
      "global model to every hospital. (2) Local training — each hospital trains on its own " +
      "patients; raw records never leave the building, but because patient populations differ " +
      "(non-IID data) the local models drift in different directions. (3) Upload — hospitals " +
      "send only model weights, optionally with differential-privacy noise added. (4) Aggregate " +
      "— the server averages the weights, weighting each hospital by its number of patients: " +
      "w = Σ (n_k / n) · w_k. Repeat for many rounds and the global model improves for everyone, " +
      "including small hospitals that could never train a good model alone. Raise the " +
      "heterogeneity slider to see client drift grow, and the privacy-noise slider to see the " +
      "accuracy cost of stronger privacy.",
    sliders: [
      { id:"het", label:"Data heterogeneity (non-IID)", min:0, max:1, step:0.05, value:0.55,
        fmt:function(v){return Math.round(v*100)+"%";} },
      { id:"noise", label:"Privacy noise (DP)", min:0, max:0.5, step:0.02, value:0.08,
        fmt:function(v){return "σ="+v.toFixed(2);} }],
    PHASES: ["1 · Broadcast global model","2 · Train locally (data stays home)",
      "3 · Upload weights only","4 · Weighted average (FedAvg)"],
    HOSP: [
      { name:"Hospital A", n:120, opt:[1.6,0.4] },
      { name:"Hospital B", n:80,  opt:[-0.6,1.7] },
      { name:"Hospital C", n:200, opt:[0.9,-1.2] },
      { name:"Hospital D", n:60,  opt:[-1.5,-0.8] }],
    init: function (s) {
      s.round = 1; s.phase = 0; s.global = [0,0]; s.local = null;
      s.history = []; s.losses = [federated.loss(s,[0,0],0.55)]; s.drift = 0;
    },
    optimum: function (het) {
      var tot = 0, o = [0,0];
      federated.HOSP.forEach(function (h) { tot += h.n;
        o[0] += h.n * h.opt[0] * het; o[1] += h.n * h.opt[1] * het; });
      return [o[0]/tot, o[1]/tot];
    },
    loss: function (s, w, het) {
      var o = federated.optimum(het);
      return Math.hypot(w[0]-o[0], w[1]-o[1]);
    },
    snap: function (s) {
      return JSON.stringify({ round:s.round, phase:s.phase, global:s.global,
        local:s.local, losses:s.losses, drift:s.drift });
    },
    step: function (s, p) {
      s.history.push(federated.snap(s)); if (s.history.length > 200) s.history.shift();
      if (s.phase === 0) { /* local training: drift toward each hospital's optimum */
        s.local = federated.HOSP.map(function (h) {
          return [s.global[0] + 0.55*(h.opt[0]*p.het - s.global[0]),
                  s.global[1] + 0.55*(h.opt[1]*p.het - s.global[1])];
        });
        s.drift = s.local.reduce(function (a, w) {
          return a + Math.hypot(w[0]-s.global[0], w[1]-s.global[1]); }, 0) / s.local.length;
        s.phase = 1;
      } else if (s.phase === 1) {
        s.phase = 2; /* upload: nothing moves except weights */
      } else if (s.phase === 2) { /* FedAvg weighted by patient count + DP noise */
        var tot = federated.HOSP.reduce(function (a,h){return a+h.n;},0), g = [0,0];
        s.local.forEach(function (w, i) {
          g[0] += federated.HOSP[i].n/tot * w[0];
          g[1] += federated.HOSP[i].n/tot * w[1];
        });
        var r = rng(s.seed + s.round * 7919);
        g[0] += gauss(r) * p.noise; g[1] += gauss(r) * p.noise;
        s.global = g; s.phase = 3;
        s.losses.push(federated.loss(s, g, p.het));
        if (s.losses.length > 40) s.losses.shift();
      } else {
        s.phase = 0; s.round++; s.local = null;
      }
    },
    back: function (s) {
      var prev = s.history.pop(); if (!prev) return;
      var o = JSON.parse(prev);
      ["round","phase","global","local","losses","drift"].forEach(function (k) { s[k] = o[k]; });
    },
    draw: function (ctx, W, H, s, p, C) {
      text(ctx, "Round " + s.round + " · " + federated.PHASES[s.phase], 28, 34, 19, C.ink, "left", 800);
      text(ctx, "global w = [" + s.global[0].toFixed(2) + ", " + s.global[1].toFixed(2) + "]",
        W-28, 34, 15, C.teal, "right", 700);
      var sx = W/2, sy = 118;
      var xs = [128, 336, 544, 752], hy = 372;
      xs.forEach(function (x, i) {
        var up = s.phase === 2, down = s.phase === 0;
        ctx.strokeStyle = up ? C.coral : C.teal;
        ctx.globalAlpha = (up || down) ? .95 : .28;
        ctx.lineWidth = (up || down) ? 3.5 : 1.6;
        ctx.beginPath(); ctx.moveTo(sx, sy+44); ctx.lineTo(x, hy-64); ctx.stroke();
        var t = up ? 0.22 : 0.78, ax = lerp(sx, x, t), ay = lerp(sy+44, hy-64, t);
        ctx.beginPath(); ctx.arc(ax, ay, 6, 0, 6.283);
        ctx.fillStyle = up ? C.coral : C.teal; ctx.fill(); ctx.globalAlpha = 1;
        if (down) text(ctx, "model ↓", (sx+x)/2, (sy+44+hy-64)/2 - 14, 12, C.faint, "center", 600);
        if (up) text(ctx, "weights ↑", (sx+x)/2, (sy+44+hy-64)/2 - 14, 12, C.coral, "center", 700);
      });
      roundRect(ctx, sx-118, sy-44, 236, 88, 16);
      ctx.fillStyle = C.deep; ctx.fill();
      text(ctx, "☁  Central server", sx, sy-14, 18, "#ffffff", "center", 800);
      text(ctx, s.phase === 3 ? "averaging…" : "global model", sx, sy+18, 14, "#bfe8df", "center", 600);
      xs.forEach(function (x, i) {
        var h = federated.HOSP[i];
        roundRect(ctx, x-92, hy-58, 184, 128, 16);
        ctx.fillStyle = C.card; ctx.fill();
        ctx.strokeStyle = s.phase === 1 ? C.gold : C.line;
        ctx.lineWidth = s.phase === 1 ? 3 : 1.5; ctx.stroke();
        text(ctx, "🏥 " + h.name, x, hy-30, 16, C.ink, "center", 800);
        text(ctx, h.n + " patients · data stays here 🔒", x, hy-4, 12.5, C.faint, "center", 600);
        var w = s.local ? s.local[i] : s.global;
        text(ctx, "w = [" + w[0].toFixed(2) + ", " + w[1].toFixed(2) + "]",
          x, hy+24, 14, s.local ? C.coral : C.teal, "center", 700);
        text(ctx, "weight " + Math.round(h.n/460*100) + "% in average", x, hy+48, 12, C.faint, "center", 600);
      });
      var bx = 28, by = H-52, bw = 300, bh = 34;
      text(ctx, "global-model error ↓", bx, by-14, 12, C.faint, "left", 700);
      ctx.strokeStyle = C.line; ctx.lineWidth = 1.5;
      ctx.strokeRect(bx, by, bw, bh);
      if (s.losses.length > 1) {
        var max = Math.max.apply(null, s.losses.concat([0.4]));
        ctx.strokeStyle = C.teal; ctx.lineWidth = 2.5; ctx.beginPath();
        s.losses.forEach(function (v, i) {
          var px = bx + bw * i/(s.losses.length-1), py = by + bh - 4 - (bh-8) * v/max;
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        });
        ctx.stroke();
      }
      text(ctx, "error " + s.losses[s.losses.length-1].toFixed(2) +
        (s.drift ? " · avg client drift " + s.drift.toFixed(2) : ""),
        W-28, H-34, 14, C.ink, "right", 700);
    },
    status: function (s, p) {
      if (s.phase === 0) return "<strong>Round " + s.round + ", broadcast.</strong> Every hospital " +
        "receives the same global model. Press <strong>Next</strong> to train locally.";
      if (s.phase === 1) return "<strong>Local training.</strong> Patient data never leaves each " +
        "hospital 🔒, but different patient mixes pull the models apart — average drift " +
        "<strong>" + s.drift.toFixed(2) + "</strong>. More heterogeneity = more drift.";
      if (s.phase === 2) return "<strong>Upload.</strong> Only weights travel, never records. " +
        "With privacy noise σ=" + p.noise.toFixed(2) + " the server sees even less about any " +
        "single patient — at some accuracy cost.";
      return "<strong>FedAvg done.</strong> New global w = [" + s.global[0].toFixed(2) + ", " +
        s.global[1].toFixed(2) + "], weighted by patient count (Hospital C counts most). " +
        "Error is now <strong>" + s.losses[s.losses.length-1].toFixed(2) + "</strong>. Next round ↻";
    }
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


  /* ================= CSS Animations (easing race) ================= */
  function cubicBezier(x1, y1, x2, y2) {
    return function (t) {
      var u = t, i, x, dx;
      for (i = 0; i < 8; i++) {
        x = 3*(1-u)*(1-u)*u*x1 + 3*(1-u)*u*u*x2 + u*u*u;
        dx = 3*(1-u)*(1-u)*x1 + 6*(1-u)*u*(x2-x1) + 3*u*u*(1-x2);
        u = clamp(u - (x - t) / Math.max(dx, 1e-6), 0, 1);
      }
      return 3*(1-u)*(1-u)*u*y1 + 3*(1-u)*u*u*y2 + u*u*u;
    };
  }
  function easeOutBounce(t) {
    var n1 = 7.5625, d1 = 2.75;
    if (t < 1/d1) return n1*t*t;
    if (t < 2/d1) { t -= 1.5/d1; return n1*t*t + .75; }
    if (t < 2.5/d1) { t -= 2.25/d1; return n1*t*t + .9375; }
    t -= 2.625/d1; return n1*t*t + .984375;
  }
  var EASINGS = [
    { name:"linear", css:"linear", fn:function(t){return t;} },
    { name:"ease", css:"ease", fn:cubicBezier(.25,.1,.25,1) },
    { name:"ease-in-out", css:"ease-in-out", fn:cubicBezier(.42,0,.58,1) },
    { name:"bounce", css:"cubic-bezier(.34,1.56,.64,1)", fn:easeOutBounce }
  ];
  var cssSim = {
    title: "The easing race: same duration, different speed", kicker: "CSS animations",
    tickMs: 40,
    desc: "Four balls, one duration. Press Play and watch how animation-timing-function changes the speed between the same 0% and 100% keyframes.",
    fallback: "A CSS animation interpolates between keyframes over its duration. The timing " +
      "function (easing) decides how fast the value moves at each moment: linear moves at a " +
      "constant speed; ease starts fast and settles gently; ease-in-out is slow at both ends " +
      "and fast in the middle; a bounce curve overshoots and settles. All four finish at the " +
      "same time — easing changes the journey, not the destination. In code: " +
      "animation: slide 1.6s ease-in-out infinite alternate; — try changing ease-in-out to " +
      "linear and feel how mechanical it becomes. Scrub the progress slider to compare where " +
      "each ball is at the same instant.",
    sliders: [
      { id:"progress", label:"Keyframe progress", min:0, max:1, step:0.005, value:0,
        fmt:function(v){return Math.round(v*100)+"%";} },
      { id:"duration", label:"Duration (s)", min:0.6, max:4, step:0.2, value:1.6,
        fmt:function(v){return v.toFixed(1)+"s";} }],
    init: function (s) { s.dir = 1; },
    step: function (s, p, setParam) {
      var next = p.progress + s.dir * (0.04 / p.duration);
      if (next >= 1) { next = 1; s.dir = -1; }
      if (next <= 0) { next = 0; s.dir = 1; }
      setParam("progress", next);
    },
    back: function (s, p, setParam) {
      setParam("progress", clamp(p.progress - 0.04 / p.duration, 0, 1));
    },
    draw: function (ctx, W, H, s, p, C) {
      var colors = [C.faint, C.teal, C.gold, C.coral];
      var x0 = 210, x1 = 800;
      text(ctx, "0% keyframe", x0, 52, 15, C.faint, "center", 700);
      text(ctx, "100% keyframe", x1, 52, 15, C.faint, "center", 700);
      EASINGS.forEach(function (e, i) {
        var y = 105 + i * 92, v = e.fn(p.progress), bx = lerp(x0, x1, v);
        text(ctx, e.name, 24, y, 19, C.ink, "left", 800);
        ctx.strokeStyle = C.line; ctx.lineWidth = 3; ctx.setLineDash([7,7]);
        ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke();
        ctx.setLineDash([]);
        ctx.strokeStyle = colors[i]; ctx.lineWidth = 5; ctx.lineCap = "round";
        ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(bx, y); ctx.stroke();
        ctx.fillStyle = colors[i];
        ctx.beginPath(); ctx.arc(bx, y, 19, 0, 6.283); ctx.fill();
        ctx.fillStyle = "rgba(255,255,255,.85)";
        ctx.beginPath(); ctx.arc(bx - 6, y - 6, 6, 0, 6.283); ctx.fill();
        text(ctx, Math.round(v*100) + "%", x1 + 34, y, 17, colors[i], "left", 800);
      });
      /* mini easing-curve graph */
      var gx = 210, gy = 452, gw = 590, gh = 44;
      ctx.strokeStyle = C.line; ctx.lineWidth = 1.5;
      ctx.strokeRect(gx, gy - gh, gw, gh);
      EASINGS.forEach(function (e, i) {
        ctx.strokeStyle = colors[i]; ctx.lineWidth = 2.5; ctx.beginPath();
        for (var k = 0; k <= 40; k++) {
          var t = k / 40, px = gx + t * gw, py = gy - e.fn(t) * gh;
          if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
      });
      var mx = gx + p.progress * gw;
      ctx.strokeStyle = C.ink; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(mx, gy - gh); ctx.lineTo(mx, gy); ctx.stroke();
      text(ctx, "easing curves — the marker is 'now'", gx, gy + 24, 14, C.faint, "left", 600);
      text(ctx, "animation: slide " + p.duration.toFixed(1) + "s ease-in-out infinite alternate;",
        W/2, 496, 16, C.deep, "center", 700);
    },
    status: function (s, p) {
      var vals = EASINGS.map(function (e) {
        return e.name + " <strong>" + Math.round(e.fn(p.progress)*100) + "%</strong>";
      }).join(" · ");
      return "At <strong>" + Math.round(p.progress*100) + "%</strong> of the " +
        p.duration.toFixed(1) + "s duration: " + vals +
        ". Same start, same finish — only the speed in between differs.";
    }
  };

  /* ============ Ridge vs Lasso (real fits, alpha sweep) ============ */
  var ridgeLasso = {
    title: "Ridge vs Lasso: drag alpha, watch coefficients shrink", kicker: "Machine learning",
    tickMs: 160,
    desc: "Eight features, only three truly matter. Drag alpha: Ridge shrinks every coefficient smoothly, Lasso switches the useless ones off exactly.",
    fallback: "Both models fit the same data (8 features, true weights 3, 1.5, 0, 0, 2, 0, 0, 0) " +
      "with a penalty controlled by alpha. Ridge (L2, teal bars) solves (X'X + alpha*n*I)w = X'y, " +
      "so every coefficient shrinks smoothly toward zero but none reaches it. Lasso (L1, gold bars) " +
      "is solved by coordinate descent with soft-thresholding, so weak coefficients land on exactly " +
      "zero — automatic feature selection. The right panel plots validation RMSE against alpha: " +
      "too little penalty overfits, too much underfits, and the minimum in between is the alpha " +
      "cross-validation would pick. Drag the alpha slider or press Play to sweep it.",
    sliders: [
      { id:"logAlpha", label:"log10(alpha)", min:-2, max:1, step:0.05, value:-0.5,
        fmt:function(v){ return "alpha=" + Math.pow(10,v).toFixed(2); } }],
    TRUE_W: [3, 1.5, 0, 0, 2, 0, 0, 0],
    init: function (s) {
      var r = rng(s.seed), P = 8;
      function make(n) { var X = [], y = [];
        for (var i = 0; i < n; i++) { var row = [], base = gauss(r);
          for (var j = 0; j < P; j++) row.push(0.55 * base + 0.85 * gauss(r));
          var t = 0; for (var k = 0; k < P; k++) t += row[k] * ridgeLasso.TRUE_W[k];
          X.push(row); y.push(t + gauss(r) * 1.1); }
        return { X:X, y:y }; }
      s.train = make(60); s.val = make(300);
      s.curve = [];
      for (var la = -2; la <= 1.001; la += 0.1) {
        var a = Math.pow(10, la);
        s.curve.push({ la:la,
          ridge: ridgeLasso.rmse(s.val, ridgeLasso.fitRidge(s.train, a)),
          lasso: ridgeLasso.rmse(s.val, ridgeLasso.fitLasso(s.train, a)) });
      }
    },
    fitRidge: function (d, alpha) { /* (X'X + alpha*n*I) w = X'y, Gaussian elimination */
      var P = 8, n = d.X.length, A = [], b = [], i, j, k;
      for (j = 0; j < P; j++) { A.push([]); b.push(0);
        for (k = 0; k < P; k++) { var s = 0;
          for (i = 0; i < n; i++) s += d.X[i][j] * d.X[i][k];
          A[j].push(s + (j === k ? alpha * n : 0)); }
        for (i = 0; i < n; i++) b[j] += d.X[i][j] * d.y[i]; }
      for (j = 0; j < P; j++) { var piv = A[j][j];
        for (k = j; k < P; k++) A[j][k] /= piv; b[j] /= piv;
        for (i = 0; i < P; i++) { if (i === j) continue; var f = A[i][j];
          for (k = j; k < P; k++) A[i][k] -= f * A[j][k]; b[i] -= f * b[j]; } }
      return b;
    },
    fitLasso: function (d, alpha) { /* coordinate descent, soft-threshold at alpha */
      var P = 8, n = d.X.length, w = [0,0,0,0,0,0,0,0], i, j;
      var colSq = [];
      for (j = 0; j < P; j++) { var s = 0;
        for (i = 0; i < n; i++) s += d.X[i][j] * d.X[i][j]; colSq.push(s / n); }
      for (var iter = 0; iter < 300; iter++) {
        for (j = 0; j < P; j++) { var rho = 0;
          for (i = 0; i < n; i++) { var pred = 0;
            for (var k = 0; k < P; k++) if (k !== j) pred += d.X[i][k] * w[k];
            rho += d.X[i][j] * (d.y[i] - pred); }
          rho /= n;
          w[j] = Math.sign(rho) * Math.max(0, Math.abs(rho) - alpha) / colSq[j]; }
      }
      return w;
    },
    rmse: function (d, w) { var s = 0;
      d.X.forEach(function (row, i) { var p = 0;
        row.forEach(function (x, j) { p += x * w[j]; });
        s += (p - d.y[i]) * (p - d.y[i]); });
      return Math.sqrt(s / d.X.length); },
    step: function (s, p, setParam) {
      var v = p.logAlpha + 0.1; if (v > 1) v = -2; setParam("logAlpha", v);
    },
    back: function (s, p, setParam) { setParam("logAlpha", Math.max(-2, p.logAlpha - 0.1)); },
    draw: function (ctx, W, H, s, p, C) {
      var alpha = Math.pow(10, p.logAlpha);
      var wr = ridgeLasso.fitRidge(s.train, alpha), wl = ridgeLasso.fitLasso(s.train, alpha);
      /* left: grouped coefficient bars */
      var ox = 70, oy = 70, bw = 400, bh = 330, maxV = 3.6;
      var y0 = oy + bh * (maxV / (maxV + 1.2));
      text(ctx, "Coefficients at alpha = " + alpha.toFixed(2), ox, 40, 16, C.ink, "left", 700);
      ctx.strokeStyle = C.line; ctx.beginPath(); ctx.moveTo(ox, y0); ctx.lineTo(ox + bw, y0); ctx.stroke();
      var slot = bw / 8, scale = (y0 - oy) / maxV;
      for (var j = 0; j < 8; j++) {
        var cx = ox + slot * j + slot / 2;
        ctx.fillStyle = C.teal;
        ctx.fillRect(cx - 15, y0 - Math.max(0, wr[j]) * scale, 13, Math.abs(wr[j]) * scale);
        if (wr[j] < 0) ctx.fillRect(cx - 15, y0, 13, Math.abs(wr[j]) * scale);
        ctx.fillStyle = wl[j] === 0 ? C.line : C.gold;
        if (wl[j] === 0) ctx.fillRect(cx + 2, y0 - 2, 13, 3);
        else if (wl[j] > 0) ctx.fillRect(cx + 2, y0 - wl[j] * scale, 13, wl[j] * scale);
        else ctx.fillRect(cx + 2, y0, 13, Math.abs(wl[j]) * scale);
        /* true weight marker */
        ctx.strokeStyle = C.deep; ctx.lineWidth = 2; ctx.beginPath();
        ctx.moveTo(cx - 18, y0 - ridgeLasso.TRUE_W[j] * scale);
        ctx.lineTo(cx + 18, y0 - ridgeLasso.TRUE_W[j] * scale); ctx.stroke();
        text(ctx, "x" + (j + 1), cx, oy + bh + 22, 13, C.faint, "center");
      }
      ctx.fillStyle = C.teal; ctx.fillRect(ox, oy + bh + 42, 14, 10);
      text(ctx, "Ridge (L2) — shrinks, never zero", ox + 20, oy + bh + 47, 13, C.ink);
      ctx.fillStyle = C.gold; ctx.fillRect(ox, oy + bh + 64, 14, 10);
      text(ctx, "Lasso (L1) — exact zeros = dropped", ox + 20, oy + bh + 69, 13, C.ink);
      text(ctx, "— true weight (x3,x4,x6,x7,x8 are really 0)", ox, oy + bh + 92, 13, C.faint);
      /* right: validation RMSE vs alpha */
      var rx = 560, ry = 70, rw = 270, rh = 330;
      text(ctx, "Validation RMSE vs alpha", rx, 40, 16, C.ink, "left", 700);
      var lo = 1e9, hi = 0;
      s.curve.forEach(function (c) { lo = Math.min(lo, c.ridge, c.lasso); hi = Math.max(hi, c.ridge, c.lasso); });
      lo -= 0.05; hi += 0.05;
      var px = function (la) { return rx + (la + 2) / 3 * rw; };
      var py = function (v) { return ry + rh - (v - lo) / (hi - lo) * rh; };
      ctx.strokeStyle = C.line; ctx.strokeRect(rx, ry, rw, rh);
      [["ridge", C.teal], ["lasso", C.gold]].forEach(function (pair) {
        ctx.strokeStyle = pair[1]; ctx.lineWidth = 2.5; ctx.beginPath();
        s.curve.forEach(function (c, i) { var X = px(c.la), Y = py(c[pair[0]]);
          i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); });
        ctx.stroke(); });
      ctx.strokeStyle = C.coral; ctx.lineWidth = 1.6; ctx.setLineDash([5, 4]);
      ctx.beginPath(); ctx.moveTo(px(p.logAlpha), ry); ctx.lineTo(px(p.logAlpha), ry + rh); ctx.stroke();
      ctx.setLineDash([]);
      text(ctx, "alpha 0.01", rx, ry + rh + 22, 12, C.faint);
      text(ctx, "alpha 10", rx + rw, ry + rh + 22, 12, C.faint, "right");
      text(ctx, "underfit →", rx + rw, ry + 16, 12, C.faint, "right");
      text(ctx, "← overfit", rx + 4, ry + 16, 12, C.faint);
      s._wr = wr; s._wl = wl;
    },
    status: function (s, p) {
      var alpha = Math.pow(10, p.logAlpha);
      var wr = s._wr || ridgeLasso.fitRidge(s.train, alpha);
      var wl = s._wl || ridgeLasso.fitLasso(s.train, alpha);
      var nz = wl.filter(function (v) { return v !== 0; }).length;
      return "<strong>alpha = " + alpha.toFixed(2) + "</strong> · Ridge keeps all <strong>8</strong> " +
        "coefficients (smallest |w| = " + Math.min.apply(null, wr.map(Math.abs)).toFixed(3) + ") · " +
        "Lasso keeps <strong>" + nz + " of 8</strong> — the rest are exactly zero. " +
        "Validation RMSE: Ridge " + ridgeLasso.rmse(s.val, wr).toFixed(2) +
        " · Lasso " + ridgeLasso.rmse(s.val, wl).toFixed(2) + ".";
    }
  };


  /* ================= DBSCAN vs K-Means (two moons, real algorithms) ================= */
  var dbscan = {
    title: "DBSCAN vs K-Means on two moons", kicker: "Clustering",
    desc: "Same points, two ideas: K-Means cuts with straight lines between centers, DBSCAN follows density. Drag eps and watch clusters merge, split, or dissolve into noise.",
    fallback: "K-Means chooses k centers and assigns every point to its nearest center, so its " +
      "borders are straight lines and it cannot follow a curved moon shape; outliers are forced " +
      "into a cluster. DBSCAN instead grows a cluster from any core point that has at least " +
      "min_samples neighbours within radius eps, then expands through density-connected points. " +
      "It discovers the number of clusters, follows any shape, and labels sparse points as noise " +
      "(grey). Small eps fragments the moons and creates noise; a middle eps recovers two moons; " +
      "large eps merges everything into one cluster. Use the eps, min_samples and k sliders, " +
      "or press Play to sweep eps automatically.",
    sliders: [
      { id:"eps", label:"DBSCAN eps (radius)", min:0.06, max:0.45, step:0.01, value:0.16, fmt:function(v){return v.toFixed(2);} },
      { id:"minPts", label:"DBSCAN min_samples", min:2, max:12, step:1, value:5, fmt:function(v){return String(Math.round(v));} },
      { id:"k", label:"K-Means k", min:2, max:5, step:1, value:2, fmt:function(v){return String(Math.round(v));} }],
    init: function (s) {
      var r = rng(s.seed); s.data = [];
      for (var i = 0; i < 150; i++) { var a = Math.PI * r();
        s.data.push({ x: Math.cos(a) + gauss(r)*.07, y: Math.sin(a)*.72 + gauss(r)*.07 }); }
      for (var j = 0; j < 150; j++) { var b = Math.PI * r();
        s.data.push({ x: 1 - Math.cos(b) + gauss(r)*.07, y: .45 - Math.sin(b)*.72 + gauss(r)*.07 }); }
      for (var n = 0; n < 14; n++) s.data.push({ x: -1.15 + r()*3.3, y: -.75 + r()*1.9 });
      s.dir = 1;
    },
    runDbscan: function (s, eps, minPts) {
      var pts = s.data, labels = pts.map(function(){return -2;}), cluster = 0;
      function neighbours(i){ var out=[]; pts.forEach(function(q,j){
        var dx=q.x-pts[i].x, dy=q.y-pts[i].y; if (dx*dx+dy*dy <= eps*eps) out.push(j); }); return out; }
      pts.forEach(function (_, i) {
        if (labels[i] !== -2) return;
        var nb = neighbours(i);
        if (nb.length < minPts) { labels[i] = -1; return; }
        labels[i] = cluster; var queue = nb.slice();
        while (queue.length) { var j = queue.pop();
          if (labels[j] === -1) labels[j] = cluster;
          if (labels[j] !== -2) continue;
          labels[j] = cluster;
          var nb2 = neighbours(j);
          if (nb2.length >= minPts) nb2.forEach(function(m){ if (labels[m] < 0) queue.push(m); });
        }
        cluster++;
      });
      return { labels: labels, clusters: cluster,
               noise: labels.filter(function(l){return l===-1;}).length };
    },
    runKmeans: function (s, k) {
      var r = rng(987654), cents = [], i;
      for (i = 0; i < k; i++) { var p = s.data[Math.floor(r()*s.data.length)]; cents.push([p.x, p.y]); }
      var labels = s.data.map(function(){return 0;});
      for (var it = 0; it < 60; it++) {
        s.data.forEach(function (d, di) { var best = 0, bd = 1e18;
          cents.forEach(function (c, ci) { var dx=d.x-c[0], dy=d.y-c[1], dist=dx*dx+dy*dy;
            if (dist < bd) { bd = dist; best = ci; } });
          labels[di] = best; });
        cents = cents.map(function (c, ci) { var sx=0, sy=0, n=0;
          s.data.forEach(function (d, di) { if (labels[di]===ci){ sx+=d.x; sy+=d.y; n++; } });
          return n ? [sx/n, sy/n] : c; });
      }
      return { labels: labels, cents: cents };
    },
    step: function (s, p, setParam) {
      var e = p.eps + s.dir * 0.01;
      if (e >= 0.45) { e = 0.45; s.dir = -1; }
      if (e <= 0.06) { e = 0.06; s.dir = 1; }
      setParam("eps", Math.round(e*100)/100);
    },
    back: function (s, p, setParam) { setParam("eps", Math.max(0.06, Math.round((p.eps-0.02)*100)/100)); },
    draw: function (ctx, W, H, s, p, C) {
      var db = dbscan.runDbscan(s, p.eps, Math.round(p.minPts));
      var km = dbscan.runKmeans(s, Math.round(p.k));
      var cols = [C.teal, C.coral, C.gold, "#7c3aed", "#0369a1", "#be185d"];
      function panel(ox, title, labels, cents) {
        var size = 360, oy = 78, R = 1.75, cx = 0.5, cy = 0.22;
        var px = function(x){ return ox + (x-cx+R)/(2*R)*size; };
        var py = function(y){ return oy + (cy+R-y)/(2*R)*size; };
        text(ctx, title, ox, 48, 17, C.ink, "left", 800);
        ctx.strokeStyle = C.line; ctx.strokeRect(ox, oy, size, size);
        s.data.forEach(function (d, i) { var l = labels[i];
          ctx.beginPath(); ctx.arc(px(d.x), py(d.y), l < 0 ? 3.4 : 4.6, 0, 6.283);
          ctx.fillStyle = l < 0 ? "#9aa39d" : cols[l % cols.length];
          ctx.globalAlpha = l < 0 ? .75 : .92; ctx.fill(); ctx.globalAlpha = 1; });
        if (cents) cents.forEach(function (c, ci) {
          ctx.strokeStyle = C.deep; ctx.lineWidth = 3;
          ctx.beginPath(); ctx.arc(px(c[0]), py(c[1]), 11, 0, 6.283); ctx.stroke();
          text(ctx, "×", px(c[0]), py(c[1])+1, 20, C.deep, "center", 800); });
        return { px: px, py: py };
      }
      panel(45, "DBSCAN · eps=" + p.eps.toFixed(2) + ", min_samples=" + Math.round(p.minPts), db.labels, null);
      panel(475, "K-Means · k=" + Math.round(p.k) + " (× = center)", km.labels, km.cents);
      text(ctx, db.clusters + " clusters found · " + db.noise + " noise points (grey)", 45, 472, 15, C.teal, "left", 700);
      text(ctx, "every point forced into a cluster", 475, 472, 15, C.coral, "left", 700);
      text(ctx, "Drag on the canvas or press Play to sweep eps: too small fragments, too large merges.", 45, 502, 13.5, C.faint);
      s._db = db;
    },
    status: function (s, p) {
      var db = s._db || dbscan.runDbscan(s, p.eps, Math.round(p.minPts));
      if (db.clusters === 0) return "<strong>eps too small:</strong> no point has " + Math.round(p.minPts) +
        " neighbours within " + p.eps.toFixed(2) + ", so everything is noise. Raise eps.";
      if (db.clusters === 1) return "<strong>eps too large:</strong> both moons merged into one cluster (" +
        db.noise + " noise). Lower eps until the moons separate.";
      if (db.clusters === 2) return "<strong>eps = " + p.eps.toFixed(2) + ":</strong> DBSCAN recovered the two moons " +
        "and labelled " + db.noise + " sparse points as noise. K-Means still cuts both moons in half.";
      return "<strong>eps = " + p.eps.toFixed(2) + ":</strong> " + db.clusters + " fragments and " + db.noise +
        " noise points — eps is too small, the moons are shattering. Raise eps slowly.";
    }
  };

var microprocessor = {
  title: "Microprocessor vs microcontroller: where does the data travel?",
  kicker: "Microprocessors & microcontrollers",
  tickMs: 460,
  desc: "Step through fetching an instruction, reading data and switching an LED. " +
    "Watch the pulse: on the left it must leave the CPU chip every time; on the " +
    "right everything it needs is already inside one chip.",
  fallback: "A microprocessor is a CPU on its own: the chip contains the processor " +
    "core, but program memory (ROM/Flash), working memory (RAM) and input/output " +
    "live on separate chips, joined by buses on the circuit board. A microcontroller " +
    "puts the CPU, Flash program memory, RAM, timers, GPIO pins and often an ADC " +
    "inside a single chip. Walk through three jobs. (1) Fetch an instruction: the " +
    "microprocessor reads it from the external ROM chip, so the instruction crosses " +
    "the chip boundary over the board; the microcontroller reads it from Flash on " +
    "the same chip. (2) Read data: the microprocessor fetches it from the external " +
    "RAM chip, crossing the boundary again; the microcontroller reads its internal " +
    "RAM. (3) Switch an LED: the microprocessor sends the command out to a separate " +
    "I/O chip, which drives the LED; the microcontroller drives its own GPIO pin " +
    "directly (the LED itself is external in both cases). Because the microcontroller " +
    "needs fewer chips, its whole system is usually cheaper, lower-power and simpler " +
    "to build — ideal for washing machines, remotes and sensors. The microprocessor " +
    "system costs more, uses more power and is more complex to lay out, but you can " +
    "choose bigger memory and faster parts, so it suits computers and high-performance " +
    "work. Neither is 'better': it is a trade-off between flexibility and simplicity.",
  sliders: [
    { id: "stage", label: "Stage", min: 1, max: 3, step: 1, value: 1,
      fmt: function (v) {
        return ["", "1 · Fetch instruction", "2 · Read data", "3 · Control LED"][Math.round(v)] || "";
      } }],
  STAGES: [
    { name: "Fetch instruction", packet: "instruction",
      leftFrom: "ROM", rightFrom: "Flash",
      what: "the next instruction" },
    { name: "Read data", packet: "data",
      leftFrom: "RAM", rightFrom: "RAM",
      what: "the data it needs" },
    { name: "Control output pin / LED", packet: "control",
      leftFrom: "I/O chip", rightFrom: "GPIO",
      what: "the 'LED on' command" }
  ],
  init: function (s) {
    s.t = 0.3; /* pulse part-way along the bus, so frame 1 already shows the idea */
  },
  stageOf: function (p) { return clamp(Math.round(p.stage || 1), 1, 3); },
  step: function (s, p, setParam) {
    if (s.t < 0.999) { s.t = Math.min(1, s.t + 0.25); return; }
    s.t = 0;
    if (setParam) setParam("stage", microprocessor.stageOf(p) % 3 + 1);
  },
  back: function (s, p, setParam) {
    if (s.t > 0.001) { s.t = Math.max(0, s.t - 0.25); return; }
    s.t = 0.75;
    if (setParam) setParam("stage", (microprocessor.stageOf(p) + 1) % 3 + 1);
  },
  /* point at fraction t along a polyline path [[x,y],...] */
  pointOn: function (path, t) {
    var lens = [], total = 0, i, dx, dy;
    for (i = 1; i < path.length; i++) {
      dx = path[i][0] - path[i - 1][0]; dy = path[i][1] - path[i - 1][1];
      lens.push(Math.sqrt(dx * dx + dy * dy)); total += lens[i - 1];
    }
    var d = clamp(t, 0, 1) * total;
    for (i = 0; i < lens.length; i++) {
      if (d <= lens[i] || i === lens.length - 1) {
        var f = lens[i] ? d / lens[i] : 0;
        return [lerp(path[i][0], path[i + 1][0], f), lerp(path[i][1], path[i + 1][1], f)];
      }
      d -= lens[i];
    }
    return path[path.length - 1];
  },
  chip: function (ctx, C, x, y, w, h, label, sub, hot) {
    ctx.fillStyle = hot ? C.soft : C.card;
    roundRect(ctx, x, y, w, h, 9); ctx.fill();
    ctx.strokeStyle = hot ? C.gold : C.teal; ctx.lineWidth = hot ? 3.5 : 2; ctx.stroke();
    /* pins */
    ctx.strokeStyle = C.faint; ctx.lineWidth = 2;
    for (var px = x + 14; px < x + w - 6; px += 18) {
      ctx.beginPath(); ctx.moveTo(px, y); ctx.lineTo(px, y - 6); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(px, y + h); ctx.lineTo(px, y + h + 6); ctx.stroke();
    }
    text(ctx, label, x + w / 2, y + h / 2 - (sub ? 10 : 0), 15, C.ink, "center", 800);
    if (sub) text(ctx, sub, x + w / 2, y + h / 2 + 13, 11.5, C.faint, "center", 600);
  },
  wire: function (ctx, C, path, active) {
    ctx.strokeStyle = active ? C.gold : C.line;
    ctx.lineWidth = active ? 3.5 : 2;
    ctx.beginPath();
    path.forEach(function (pt, i) { i ? ctx.lineTo(pt[0], pt[1]) : ctx.moveTo(pt[0], pt[1]); });
    ctx.stroke();
  },
  pulse: function (ctx, C, path, t, color) {
    for (var k = 2; k >= 0; k--) { /* trailing dots behind the head */
      var pt = microprocessor.pointOn(path, t - k * 0.07);
      if (t - k * 0.07 < 0) continue;
      ctx.beginPath(); ctx.arc(pt[0], pt[1], k === 0 ? 7 : 5 - k, 0, 6.283);
      ctx.fillStyle = color; ctx.globalAlpha = k === 0 ? 1 : 0.45 - k * 0.15;
      ctx.fill(); ctx.globalAlpha = 1;
      if (k === 0) { ctx.strokeStyle = C.card; ctx.lineWidth = 2; ctx.stroke(); }
    }
  },
  packetLabel: function (ctx, C, path, t, label, color) {
    var pt = microprocessor.pointOn(path, t);
    var w = label.length * 7.2 + 18, x = clamp(pt[0], 40 + w / 2, 840 - w / 2);
    var y = Math.max(66, pt[1] - 24);
    ctx.fillStyle = C.card; roundRect(ctx, x - w / 2, y - 11, w, 22, 11); ctx.fill();
    ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.stroke();
    text(ctx, label, x, y + 1, 12, color, "center", 800);
  },
  led: function (ctx, C, x, y, on) {
    if (on) {
      ctx.strokeStyle = C.gold; ctx.lineWidth = 2.5;
      for (var a = 0; a < 8; a++) {
        var th = a * 0.785 + 0.39;
        ctx.beginPath();
        ctx.moveTo(x + Math.cos(th) * 21, y + Math.sin(th) * 21);
        ctx.lineTo(x + Math.cos(th) * 28, y + Math.sin(th) * 28); ctx.stroke();
      }
    }
    ctx.beginPath(); ctx.arc(x, y, 16, 0, 6.283);
    ctx.fillStyle = on ? C.gold : C.soft; ctx.fill();
    ctx.strokeStyle = on ? C.gold : C.faint; ctx.lineWidth = 2.5; ctx.stroke();
    text(ctx, "LED", x + 24, y - 8, 13, C.ink, "left", 800);
    text(ctx, on ? "ON" : "off", x + 24, y + 10, 12, on ? C.gold : C.faint, "left", 700);
  },
  meters: function (ctx, C, x, values, words) {
    var labels = ["Cost (whole system)", "Power use", "Board complexity"];
    labels.forEach(function (lab, i) {
      var y = 428 + i * 26;
      text(ctx, lab, x, y, 13, C.ink, "left", 650);
      for (var d = 0; d < 5; d++) {
        ctx.beginPath(); ctx.arc(x + 172 + d * 20, y, 6, 0, 6.283);
        ctx.fillStyle = d < values[i] ? (values[i] >= 4 ? C.coral : C.teal) : C.line;
        ctx.fill();
      }
      text(ctx, words[i], x + 282, y, 13, values[i] >= 4 ? C.coral : C.teal, "left", 800);
    });
  },
  draw: function (ctx, W, H, s, p, C) {
    var stage = microprocessor.stageOf(p), st = microprocessor.STAGES[stage - 1];
    var t = clamp(s.t || 0, 0, 1), ledOn = stage === 3 && t >= 0.72;

    /* ---- stage banner + progress dots ---- */
    text(ctx, "Stage " + stage + " of 3 · " + st.name, 28, 30, 18, C.deep, "left", 800);
    text(ctx, "same job, two designs — follow the pulse", 852, 30, 13, C.faint, "right", 600);
    for (var i = 0; i < 3; i++) {
      ctx.beginPath(); ctx.arc(404 + i * 36, 30, i === stage - 1 ? 7 : 5, 0, 6.283);
      ctx.fillStyle = i < stage - 1 ? C.teal : i === stage - 1 ? C.gold : C.line; ctx.fill();
    }

    /* ---- panels ---- */
    [[24, "MICROPROCESSOR", "CPU only — the brain, alone on its chip"],
     [448, "MICROCONTROLLER", "CPU + memory + I/O — a whole computer on one chip"]]
      .forEach(function (pn) {
        ctx.fillStyle = C.card; roundRect(ctx, pn[0], 54, 408, 348, 14); ctx.fill();
        ctx.strokeStyle = C.line; ctx.lineWidth = 1.5; ctx.stroke();
        text(ctx, pn[1], pn[0] + 20, 74, 16, C.deep, "left", 850);
        text(ctx, pn[2], pn[0] + 20, 93, 12.5, C.faint, "left", 600);
      });
    ctx.strokeStyle = C.line; ctx.lineWidth = 1.5; ctx.setLineDash([5, 6]);
    ctx.beginPath(); ctx.moveTo(440, 66); ctx.lineTo(440, 390); ctx.stroke(); ctx.setLineDash([]);

    /* ---- LEFT: microprocessor + external chips over board buses ---- */
    var leftPaths = [
      [[268, 137], [215, 137], [215, 196], [164, 196]],                    /* ROM -> CPU */
      [[268, 207], [164, 207]],                                            /* RAM -> CPU */
      [[164, 196], [215, 196], [215, 277], [268, 277], [332, 277], [332, 320]] /* CPU -> I/O -> LED */
    ];
    /* idle bus trunk + wires first, so chips sit on top */
    microprocessor.wire(ctx, C, [[215, 137], [215, 277]], false);
    leftPaths.forEach(function (path, j) {
      microprocessor.wire(ctx, C, path, j === stage - 1);
    });
    text(ctx, "bus on the circuit board", 215, 324, 11.5, C.faint, "center", 600);
    /* dashed boundary around the CPU chip alone */
    ctx.strokeStyle = C.coral; ctx.lineWidth = 2; ctx.setLineDash([6, 5]);
    roundRect(ctx, 44, 142, 128, 116, 12); ctx.stroke(); ctx.setLineDash([]);
    text(ctx, "chip boundary", 108, 130, 11.5, C.coral, "center", 750);
    microprocessor.chip(ctx, C, 52, 152, 112, 96, "CPU core", "processor only", true);
    microprocessor.chip(ctx, C, 268, 110, 128, 54, "ROM / Flash", "program", stage === 1);
    microprocessor.chip(ctx, C, 268, 180, 128, 54, "RAM", "data", stage === 2);
    microprocessor.chip(ctx, C, 268, 250, 128, 54, "I/O chip", "ports", stage === 3);
    microprocessor.led(ctx, C, 332, 338, ledOn);
    microprocessor.pulse(ctx, C, leftPaths[stage - 1], t, C.coral);
    microprocessor.packetLabel(ctx, C, leftPaths[stage - 1], t, st.packet, C.coral);
    /* verdict pill */
    ctx.fillStyle = C.soft; roundRect(ctx, 44, 364, 238, 30, 15); ctx.fill();
    ctx.strokeStyle = C.coral; ctx.lineWidth = 1.5; ctx.stroke();
    text(ctx, "✕ crosses the chip boundary", 163, 380, 13, C.coral, "center", 800);

    /* ---- RIGHT: everything inside one microcontroller chip ---- */
    var rightPaths = [
      [[628, 148], [614, 148], [614, 172], [602, 172]],                    /* Flash -> CPU */
      [[771, 122], [771, 100], [614, 100], [614, 172], [602, 172]],        /* RAM -> CPU */
      [[602, 208], [614, 208], [614, 280], [628, 280], [770, 280], [770, 354]] /* CPU -> GPIO -> pin -> LED */
    ];
    /* the single chip outline, with pins */
    ctx.fillStyle = C.soft; roundRect(ctx, 476, 110, 352, 232, 14); ctx.fill();
    ctx.strokeStyle = C.deep; ctx.lineWidth = 3; ctx.stroke();
    ctx.strokeStyle = C.faint; ctx.lineWidth = 2;
    for (var px = 496; px < 816; px += 24) {
      if (Math.abs(px - 770) > 10) {
        ctx.beginPath(); ctx.moveTo(px, 342); ctx.lineTo(px, 352); ctx.stroke();
      }
    }
    text(ctx, "← one chip outline", 494, 324, 12, C.deep, "left", 800);
    rightPaths.forEach(function (path, j) {
      microprocessor.wire(ctx, C, path, j === stage - 1);
    });
    microprocessor.chip(ctx, C, 494, 140, 108, 92, "CPU core", "", true);
    microprocessor.chip(ctx, C, 628, 122, 86, 52, "Flash", "program", stage === 1);
    microprocessor.chip(ctx, C, 728, 122, 86, 52, "RAM", "data", stage === 2);
    microprocessor.chip(ctx, C, 628, 188, 86, 52, "Timers", "", false);
    microprocessor.chip(ctx, C, 728, 188, 86, 52, "ADC", "analog in", false);
    microprocessor.chip(ctx, C, 628, 254, 186, 52, "GPIO", "output pins", stage === 3);
    microprocessor.led(ctx, C, 770, 372, ledOn);
    microprocessor.pulse(ctx, C, rightPaths[stage - 1], t, C.teal);
    microprocessor.packetLabel(ctx, C, rightPaths[stage - 1], t, st.packet, C.teal);
    ctx.fillStyle = C.soft; roundRect(ctx, 468, 364, 238, 30, 15); ctx.fill();
    ctx.strokeStyle = C.teal; ctx.lineWidth = 1.5; ctx.stroke();
    text(ctx, "✓ stays inside one chip", 587, 380, 13, C.teal, "center", 800);

    /* ---- cost / power / complexity indicators ---- */
    microprocessor.meters(ctx, C, 44, [4, 4, 5], ["High", "High", "Highest"]);
    microprocessor.meters(ctx, C, 468, [2, 1, 2], ["Low", "Lowest", "Low"]);
    text(ctx, "Trade-off: flexibility & raw power  vs  cheap, simple, low-power",
      W / 2, 506, 13, C.faint, "center", 650);
  },
  status: function (s, p) {
    var stage = microprocessor.stageOf(p), st = microprocessor.STAGES[stage - 1];
    var t = clamp(s.t || 0, 0, 1);
    var head = "<strong>Stage " + stage + " of 3 — " + st.name.toLowerCase() + ".</strong> ";
    if (stage === 3) {
      return head + "Left: the CPU must send " + st.what + " <strong>out of its chip</strong>, " +
        "across the board bus to a separate <strong>I/O chip</strong>, which drives the LED" +
        (t >= 0.72 ? " — LED <strong>ON</strong>." : ".") +
        " Right: the CPU drives its own <strong>GPIO pin</strong> on the same chip" +
        (t >= 0.72 ? " — LED <strong>ON</strong>." : ".") +
        " (The LED itself sits outside both chips.) Fewer chips means the microcontroller " +
        "system is cheaper, lower-power and simpler to build. Press <strong>Next</strong> to run it again.";
    }
    return head + "Left: " + st.what + " lives on the external <strong>" + st.leftFrom +
      " chip</strong>, so it travels over the board bus and <strong>crosses the CPU's chip " +
      "boundary</strong>. Right: the <strong>" + st.rightFrom + "</strong> is on the same chip " +
      "as the CPU, so the " + st.packet + " <strong>never leaves the chip</strong>. " +
      "Press <strong>Next</strong> to follow the pulse" +
      (stage === 1 ? ", then read data." : ", then switch the LED.");
  }
};

  /* ================= CNN convolution scan ================= */
var cnn = {
    title: "Convolution: how a CNN scans an image", kicker: "Computer vision",
    tickMs: 900,
    desc: "A tiny 3 × 3 kernel slides over a 10 × 10 image of the letter A. At every stop it " +
      "multiplies the nine pixels under it by its nine weights and adds the products up — that " +
      "single number becomes one cell of the feature map. Press Play to watch the map fill in, " +
      "switch the kernel between Edge, Blur and Sharpen, change the stride, or click any cell " +
      "of the image or feature map to jump straight to that window.",
    fallback: "Convolution in plain words: take a small grid of weights called a kernel " +
      "(here 3 × 3) and slide it across the image one stop at a time. At each stop, multiply " +
      "every pixel under the kernel by the weight sitting on top of it and add all nine " +
      "products together; that sum is written into the matching cell of a new grid called the " +
      "feature map. This is 'valid' convolution — no padding is added, so a 10 × 10 image " +
      "with a 3 × 3 kernel gives an 8 × 8 feature map at stride 1. Stride is the size of the " +
      "jump between stops: stride 2 skips every other position and shrinks the map to 4 × 4. " +
      "The kernel's nine weights never change as it slides (weight sharing), which is why one " +
      "kernel detects the same pattern everywhere in the image. An Edge kernel (centre 8, " +
      "neighbours −1) answers near zero on flat areas — the first window here is all 0.1 " +
      "background, so 0.1 × 8 plus eight lots of 0.1 × −1 is exactly 0 — and answers strongly, " +
      "positive or negative, where brightness changes suddenly. A Blur kernel (every weight " +
      "1/9) writes the local average, smoothing detail away. A Sharpen kernel (centre 5, " +
      "direct neighbours −1) boosts each pixel against its neighbours and exaggerates detail. " +
      "A real CNN learns hundreds of such kernels from data instead of using hand-made ones, " +
      "and stacks many layers so later kernels combine simple edges into shapes and objects.",
    sliders: [
      { id:"kernel", label:"Kernel", min:0, max:2, step:1, value:0,
        fmt:function(v){ return ["Edge","Blur","Sharpen"][clamp(Math.round(v),0,2)]; } },
      { id:"stride", label:"Stride", min:1, max:2, step:1, value:1,
        fmt:function(v){ return Math.round(v) + " px"; } }],
    NAMES: ["Edge","Blur","Sharpen"],
    KERNELS: [
      [[-1,-1,-1],[-1,8,-1],[-1,-1,-1]],                              /* Edge    */
      [[1/9,1/9,1/9],[1/9,1/9,1/9],[1/9,1/9,1/9]],                    /* Blur    */
      [[0,-1,0],[-1,5,-1],[0,-1,0]]],                                /* Sharpen */
    IMG: [ /* 10 × 10 letter A — "#" = 0.9 (stroke), "." = 0.1 (background) */
      "....##....",
      "...####...",
      "...#..#...",
      "..##..##..",
      "..##..##..",
      ".########.",
      ".##....##.",
      ".##....##.",
      ".##....##.",
      ".........."],
    init: function (s) { s.pos = 0; },
    calc: function (s, p) { /* everything the current window implies, from s.pos + params */
      var kIdx = clamp(Math.round((p && p.kernel) || 0), 0, 2);
      var stride = clamp(Math.round((p && p.stride) || 1), 1, 2);
      var outN = Math.floor((10 - 3) / stride) + 1;      /* valid conv: 8 (stride 1) or 4 (stride 2) */
      var total = outN * outN;
      var pos = ((Math.round(s.pos || 0) % total) + total) % total;
      s.pos = pos;                                       /* keep state valid if stride just changed */
      var row = Math.floor(pos / outN), col = pos % outN;
      var kern = cnn.KERNELS[kIdx], feature = [], terms = [], sum = 0, i, j, r, c, v;
      function pix(rr, cc) { return cnn.IMG[rr].charAt(cc) === "#" ? 0.9 : 0.1; }
      for (r = 0; r < outN; r++) for (c = 0; c < outN; c++) {
        v = 0;
        for (i = 0; i < 3; i++) for (j = 0; j < 3; j++)
          v += pix(r * stride + i, c * stride + j) * kern[i][j];
        feature.push(v);
      }
      for (i = 0; i < 3; i++) for (j = 0; j < 3; j++) {
        var px = pix(row * stride + i, col * stride + j);
        terms.push({ px:px, w:kern[i][j] });
        sum += px * kern[i][j];
      }
      return { kIdx:kIdx, name:cnn.NAMES[kIdx], kern:kern, stride:stride, outN:outN,
               total:total, pos:pos, row:row, col:col,
               top:row * stride, left:col * stride, pix:pix,
               feature:feature, terms:terms, sum:sum };
    },
    step: function (s, p) { var c = cnn.calc(s, p); s.pos = (c.pos + 1) % c.total; },
    back: function (s, p) { var c = cnn.calc(s, p); s.pos = (c.pos - 1 + c.total) % c.total; },
    pointer: function (s, p, x, y, set) { /* x,y in 0..1 of canvas — click to jump */
      var c = cnn.calc(s, p), px = x * 880, py = y * 520;
      if (px >= 36 && px < 336 && py >= 80 && py < 380) {            /* input image */
        var ic = Math.floor((px - 36) / 30), ir = Math.floor((py - 80) / 30);
        s.pos = clamp(Math.floor(ir / c.stride), 0, c.outN - 1) * c.outN +
                clamp(Math.floor(ic / c.stride), 0, c.outN - 1);
      } else if (px >= 572 && px < 844 && py >= 94 && py < 366) {    /* feature map */
        var cell = 272 / c.outN;
        s.pos = clamp(Math.floor((py - 94) / cell), 0, c.outN - 1) * c.outN +
                clamp(Math.floor((px - 572) / cell), 0, c.outN - 1);
      } else if (set && px >= 388 && px < 520 && py >= 164 && py < 296) {
        set("kernel", (c.kIdx + 1) % 3);                              /* kernel: cycle it */
      }
    },
    draw: function (ctx, W, H, s, p, C) {
      var c = cnn.calc(s, p), i, j, r, col, x, y, v, n, a;
      function f2(vv) { var t = vv.toFixed(2); return t === "-0.00" ? "0.00" : t; }
      function wLabel(w) { return c.kIdx === 1 ? "1/9" : String(w).replace("-", "−"); }
      function panel(px, py, pw, ph) {
        ctx.fillStyle = C.card; roundRect(ctx, px, py, pw, ph, 12); ctx.fill();
        ctx.strokeStyle = C.line; ctx.lineWidth = 1; roundRect(ctx, px, py, pw, ph, 12); ctx.stroke();
      }
      function arrow(x1, x2, yy, label) {
        text(ctx, label, (x1 + x2) / 2, yy - 20, 11.5, C.faint, "center", 700);
        ctx.strokeStyle = C.teal; ctx.lineWidth = 2.5; ctx.setLineDash([5, 4]);
        ctx.beginPath(); ctx.moveTo(x1, yy); ctx.lineTo(x2 - 8, yy); ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = C.teal; ctx.beginPath();
        ctx.moveTo(x2, yy); ctx.lineTo(x2 - 9, yy - 5); ctx.lineTo(x2 - 9, yy + 5);
        ctx.closePath(); ctx.fill();
      }

      /* headings */
      text(ctx, "Input image", 186, 38, 15, C.deep, "center", 750);
      text(ctx, "10 × 10 pixels · letter A", 186, 60, 12.5, C.faint, "center", 600);
      text(ctx, "Kernel (filter)", 454, 38, 15, C.deep, "center", 750);
      text(ctx, "3 × 3 · " + c.name, 454, 60, 12.5, C.faint, "center", 600);
      text(ctx, "Feature map", 708, 38, 15, C.deep, "center", 750);
      text(ctx, c.outN + " × " + c.outN + " · stride " + c.stride + " · valid, no padding",
           708, 60, 12.5, C.faint, "center", 600);

      /* ---- left: input image with the sliding 3 × 3 window ---- */
      panel(28, 72, 316, 316);
      for (r = 0; r < 10; r++) for (col = 0; col < 10; col++) {
        v = c.pix(r, col); x = 36 + col * 30; y = 80 + r * 30;
        ctx.fillStyle = C.soft; ctx.fillRect(x + 1, y + 1, 28, 28);
        ctx.fillStyle = C.ink; ctx.globalAlpha = 0.06 + 0.88 * v;
        ctx.fillRect(x + 1, y + 1, 28, 28); ctx.globalAlpha = 1;
      }
      x = 36 + c.left * 30; y = 80 + c.top * 30;                     /* window highlight */
      ctx.fillStyle = C.gold; ctx.globalAlpha = 0.20; ctx.fillRect(x, y, 90, 90);
      ctx.globalAlpha = 1;
      for (i = 0; i < 3; i++) for (j = 0; j < 3; j++) {
        v = c.pix(c.top + i, c.left + j);
        text(ctx, v.toFixed(1), x + j * 30 + 15, y + i * 30 + 15, 11,
             v > 0.5 ? C.card : C.ink, "center", 700);
      }
      ctx.strokeStyle = C.coral; ctx.lineWidth = 3.5; ctx.strokeRect(x + 1.5, y + 1.5, 87, 87);
      text(ctx, "0.9 = stroke · 0.1 = background", 186, 404, 12, C.faint, "center", 600);

      arrow(344, 384, 230, "slide");

      /* ---- middle: kernel matrix ---- */
      panel(380, 156, 148, 148);
      var maxAbs = 0;
      for (i = 0; i < 3; i++) for (j = 0; j < 3; j++)
        maxAbs = Math.max(maxAbs, Math.abs(c.kern[i][j]));
      for (i = 0; i < 3; i++) for (j = 0; j < 3; j++) {
        v = c.kern[i][j]; x = 388 + j * 44; y = 164 + i * 44;
        a = v === 0 ? 0 : 0.22 + 0.68 * Math.abs(v) / maxAbs;
        ctx.fillStyle = C.soft; ctx.fillRect(x + 1, y + 1, 42, 42);
        if (a > 0) { ctx.fillStyle = v >= 0 ? C.teal : C.coral; ctx.globalAlpha = a;
                     ctx.fillRect(x + 1, y + 1, 42, 42); ctx.globalAlpha = 1; }
        text(ctx, wLabel(v), x + 22, y + 22, 15, a > 0.55 ? C.card : C.ink, "center", 750);
      }
      text(ctx, "same 9 weights", 454, 326, 12.5, C.teal, "center", 700);
      text(ctx, "at every stop", 454, 346, 12.5, C.faint, "center", 600);
      text(ctx, "click kernel to switch", 454, 374, 11.5, C.faint, "center", 600);

      arrow(528, 568, 230, "write");

      /* ---- right: feature map, filled cell by cell up to the current stop ---- */
      panel(564, 86, 288, 288);
      var cell = 272 / c.outN;
      for (r = 0; r < c.outN; r++) for (col = 0; col < c.outN; col++) {
        var idx = r * c.outN + col;
        x = 572 + col * cell; y = 94 + r * cell;
        ctx.fillStyle = C.soft; ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
        if (idx <= c.pos) {
          v = c.feature[idx];
          n = c.kIdx === 0 ? clamp(v / 6, -1, 1)
            : c.kIdx === 1 ? clamp(v, 0, 1)
            : clamp(v / 3, -1, 1);
          a = 0.16 + 0.74 * Math.abs(n);
          ctx.fillStyle = n >= 0 ? C.teal : C.coral; ctx.globalAlpha = a;
          ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2); ctx.globalAlpha = 1;
          text(ctx, f2(v), x + cell / 2, y + cell / 2, cell > 40 ? 14 : 10.5,
               a > 0.55 ? C.card : C.ink, "center", idx === c.pos ? 800 : 650);
        } else {
          text(ctx, "·", x + cell / 2, y + cell / 2, 14, C.faint, "center", 700);
        }
        if (idx === c.pos) {
          ctx.strokeStyle = C.coral; ctx.lineWidth = 3.5;
          ctx.strokeRect(x + 1.5, y + 1.5, cell - 3, cell - 3);
        }
      }
      text(ctx, "teal = positive · coral = negative", 708, 390, 12, C.faint, "center", 600);
      ctx.fillStyle = C.soft; roundRect(ctx, 572, 404, 272, 6, 3); ctx.fill();
      ctx.fillStyle = C.teal;
      roundRect(ctx, 572, 404, Math.max(6, 272 * (c.pos + 1) / c.total), 6, 3); ctx.fill();

      /* ---- bottom: numeric multiply-add readout for the current window ---- */
      ctx.fillStyle = C.soft; roundRect(ctx, 36, 424, 808, 74, 12); ctx.fill();
      text(ctx, "This window: multiply each pixel by the weight on top of it, add all nine.",
           56, 446, 13.5, C.ink, "left", 650);
      text(ctx, "cell " + (c.pos + 1) + " / " + c.total + "  →  feature[" + c.row + "][" + c.col +
           "] = " + f2(c.sum), 824, 446, 13.5, C.deep, "right", 800);
      var line = c.terms.map(function (t) {
        return t.px.toFixed(2) + "×" + wLabel(t.w);
      }).join(" + ") + "  =  " + f2(c.sum);
      var size = 14.5;
      ctx.font = "700 " + size + "px Inter, system-ui, sans-serif";
      while (ctx.measureText(line).width > 768 && size > 10) {
        size -= 0.5; ctx.font = "700 " + size + "px Inter, system-ui, sans-serif";
      }
      text(ctx, line, 440, 476, size, C.deep, "center", 700);
    },
    status: function (s, p) {
      var c = cnn.calc(s, p);
      var t = c.sum.toFixed(2); if (t === "-0.00") t = "0.00";
      var meaning = c.kIdx === 0
        ? (Math.abs(c.sum) < 0.05
            ? "Near zero — this patch is flat, so there is no edge here."
            : "A strong answer means brightness changes suddenly here: an edge.")
        : c.kIdx === 1
        ? "That is the average brightness of the patch — detail is smoothed away."
        : "The centre pixel is boosted against its neighbours, exaggerating detail.";
      return "<strong>" + c.name + " kernel, stride " + c.stride + " — cell " + (c.pos + 1) +
        " of " + c.total + ".</strong> The window over input rows " + (c.top + 1) + "–" +
        (c.top + 3) + ", columns " + (c.left + 1) + "–" + (c.left + 3) + " gives <strong>" +
        t + "</strong>. " + meaning +
        (c.pos === c.total - 1
          ? " That was the last cell — Next wraps back to the start and refills the map."
          : " Press Play and watch the feature map fill in one cell per stop.") +
        (c.stride === 2
          ? " <em>Stride 2 jumps two pixels at a time, so the map shrinks from 8 × 8 to 4 × 4.</em>"
          : "");
    }
  };

  var SIMS = { cnn:cnn, css:cssSim, backprop:backprop, vit:vit, diffusion:diffusion, sql:sql, logistic:logistic, federated:federated, "pale-blue-dot|cnn":pale, "embedded-iot":embeddedIot, xai:xai , "ridge-lasso":ridgeLasso , "dbscan-kmeans":dbscan, microprocessor:microprocessor };

  /* ================= shell: controls, a11y, lifecycle ================= */
  /* Map a blog post to its simulation, so every article gets an animated sim:
     <div data-sim-auto data-category="Databases" data-title="SQL joins"></div> */
  function suggestSim(title, category) {
    var t = ((title || "") + " " + (category || "")).toLowerCase();
    if (/css|animation|keyframe|easing/.test(t)) return "css";
    if (/federated|fedavg|privacy-preserving/.test(t)) return "federated";
    if (/backprop|gradient|neural|perceptron|deep learning/.test(t)) return "backprop";
    if (/convolution|cnn/.test(t)) return "cnn";
    if (/vision|vit|image|attention/.test(t)) return "vit";
    if (/diffusion|generative|gan|denois|stable/.test(t)) return "diffusion";
    if (/explainab|xai|shap|lime|grad-cam|interpretab/.test(t)) return "xai";
    if (/dbscan|k-?means|cluster/.test(t)) return "dbscan-kmeans";
    if (/sql|database|query|index|join/.test(t)) return "sql";
    if (/microprocessor|microcontroller/.test(t)) return "microprocessor";
    if (/embedded|iot|sensor|esp32|arduino|mqtt|gateway/.test(t)) return "embedded-iot";
      if (/ridge|lasso|regular|overfit/.test(t)) return "ridge-lasso";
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
