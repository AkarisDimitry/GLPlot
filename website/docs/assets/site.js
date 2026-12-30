(() => {
  "use strict";

  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const reading = document.querySelector(".gp-read");
  const motionOff = () => reducedMotion.matches || document.body.classList.contains("gp-reading");

  function setReading(enabled) {
    document.body.classList.toggle("gp-reading", enabled);
    reading?.setAttribute("aria-pressed", String(enabled));
    document.querySelectorAll(".gp-demo video").forEach(video => {
      if (motionOff()) video.pause();
      else if (!video.closest("[hidden]")) video.play().catch(() => {});
    });
  }

  try {
    setReading(localStorage.getItem("glplot-reading") === "true");
  } catch {
    setReading(false);
  }
  reading?.addEventListener("click", () => {
    const enabled = !document.body.classList.contains("gp-reading");
    setReading(enabled);
    try { localStorage.setItem("glplot-reading", String(enabled)); } catch {}
  });
  reducedMotion.addEventListener("change", () => setReading(document.body.classList.contains("gp-reading")));

  async function copyText(text, button) {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const field = document.createElement("textarea");
      field.value = text;
      field.style.position = "fixed";
      field.style.opacity = "0";
      document.body.append(field);
      field.select();
      const copied = document.execCommand("copy");
      field.remove();
      if (!copied) {
        button.textContent = "Copy unavailable";
        return;
      }
    }
    const old = button.textContent;
    button.textContent = "Copied!";
    setTimeout(() => { button.textContent = old; }, 1600);
  }
  document.querySelectorAll("[data-copy]").forEach(button => {
    button.addEventListener("click", () => copyText(button.dataset.copy, button));
  });

  function seeded(seed) {
    return () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };
  }

  function setupCanvas(canvas) {
    const bounds = canvas.getBoundingClientRect();
    const scale = Math.min(devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.round(bounds.width));
    const height = Math.max(1, Math.round(bounds.height));
    if (canvas.width !== Math.round(width * scale) || canvas.height !== Math.round(height * scale)) {
      canvas.width = Math.round(width * scale);
      canvas.height = Math.round(height * scale);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    return {ctx, width, height};
  }

  const network = document.querySelector(".gp-network");
  if (network) {
    const hero = network.parentElement;
    const random = seeded(119);
    let pointer = null, ripple = null, lastFrame = 0;
    const nodes = Array.from({length: 115}, () => ({
      x: random(), y: random(), phase: random() * Math.PI * 2, size: random()
    }));
    hero.addEventListener("pointermove", event => {
      const rect = hero.getBoundingClientRect();
      pointer = [event.clientX - rect.left, event.clientY - rect.top];
    });
    hero.addEventListener("pointerleave", () => { pointer = null; });
    hero.addEventListener("pointerdown", event => {
      if (event.target.closest("a,button,video,canvas:not(.gp-network)")) return;
      const rect = hero.getBoundingClientRect();
      ripple = {x: event.clientX - rect.left, y: event.clientY - rect.top, time: performance.now()};
    });
    function frame(time) {
      requestAnimationFrame(frame);
      if (document.hidden || time - lastFrame < (motionOff() ? 250 : 32)) return;
      lastFrame = time;
      const {ctx, width, height} = setupCanvas(network);
      ctx.clearRect(0, 0, width, height);
      const t = motionOff() ? 0 : time * .00045;
      const points = nodes.map(n => ({
        x: n.x * width + Math.sin(t + n.phase) * 18,
        y: n.y * height + Math.cos(t * .8 + n.phase) * 15,
        size: n.size
      }));
      for (let i = 0; i < points.length; i++) {
        const a = points[i];
        for (let j = i + 1; j < points.length; j++) {
          const b = points[j];
          const distance = Math.hypot(a.x - b.x, a.y - b.y);
          const threshold = width < 700 ? 100 : 176;
          if (distance > threshold) continue;
          const near = pointer && Math.hypot(a.x - pointer[0], a.y - pointer[1]) < 145;
          ctx.strokeStyle = "rgba(190,175,241," + ((1 - distance / threshold) * (near && !motionOff() ? .55 : .20)) + ")";
          ctx.lineWidth = .8;
          ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
        }
        let radius = a.size > .82 ? 2.6 : 1.5;
        if (ripple && !motionOff()) {
          const wave = (time - ripple.time) * .36;
          radius += Math.max(0, 1 - Math.abs(Math.hypot(a.x - ripple.x, a.y - ripple.y) - wave) / 36) * 3;
          if (wave > width + height) ripple = null;
        }
        ctx.fillStyle = a.size > .82 ? "#d5c3ff99" : "#b0a3e975";
        ctx.beginPath(); ctx.arc(a.x, a.y, radius, 0, Math.PI * 2); ctx.fill();
      }
    }
    requestAnimationFrame(frame);
  }

  document.querySelectorAll("[data-catalog]").forEach(catalog => {
    const search = catalog.querySelector("[data-catalog-search]");
    const buttons = [...catalog.querySelectorAll("[data-filter]")];
    const cards = [...catalog.querySelectorAll("[data-category]")];
    let category = "all";
    function filter() {
      const query = search.value.trim().toLowerCase();
      let count = 0;
      cards.forEach(card => {
        const match = (category === "all" || card.dataset.category === category) &&
          card.textContent.toLowerCase().includes(query);
        card.hidden = !match;
        if (match) count++;
      });
      catalog.querySelector("[data-empty]").hidden = count > 0;
    }
    search.addEventListener("input", filter);
    buttons.forEach(button => button.addEventListener("click", () => {
      category = button.dataset.filter;
      buttons.forEach(item => item.setAttribute("aria-pressed", String(item === button)));
      filter();
    }));
  });

  let galaxyRequest;
  function galaxyData(url) {
    if (!galaxyRequest) galaxyRequest = fetch(url).then(response => {
      if (!response.ok) throw new Error("Galaxy coordinates unavailable");
      return response.json();
    }).catch(error => { galaxyRequest = null; throw error; });
    return galaxyRequest;
  }

  document.querySelectorAll("[data-galaxy]").forEach(widget => {
    const canvas = widget.querySelector(".gp-galaxy-canvas");
    const status = widget.querySelector("[data-galaxy-status]");
    const tabs = [...widget.querySelectorAll("[data-tab]")];
    const video = widget.querySelector("video");
    let points, requested = false, azimuth = -.85, elevation = .5, zoom = 1, drag = null;

    function draw() {
      if (!points || !canvas.getClientRects().length) return;
      const {ctx, width, height} = setupCanvas(canvas);
      if (width < 2 || height < 2) return;
      ctx.fillStyle = "#141622"; ctx.fillRect(0, 0, width, height);
      const ca = Math.cos(azimuth), sa = Math.sin(azimuth);
      const ce = Math.cos(elevation), se = Math.sin(elevation);
      const scale = Math.min(width, height) * .057 * zoom;
      function project(x, y, z) {
        const horizontal = x * ca - y * sa;
        const depth = x * sa + y * ca;
        return [width / 2 + horizontal * scale, height / 2 - (z * ce - depth * se) * scale];
      }
      ctx.strokeStyle = "#b8adde25"; ctx.lineWidth = .7;
      for (let i = -8; i <= 8; i += 2) {
        for (const [a,b] of [[project(i,-8,-2),project(i,8,-2)],[project(-8,i,-2),project(8,i,-2)]]) {
          ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke();
        }
      }
      const palette = ["#fff5d9","#ffdab7","#ffbd9e","#f1a7bb","#eb99c5","#c9a4ff","#a798f3","#777bd6"];
      for (const [x, y, z, radius] of points) {
        const [px, py] = project(x, y, z);
        const size = .65 + 1.4 * Math.exp(-radius / 2.6);
        ctx.fillStyle = palette[Math.min(7, Math.floor(radius))];
        ctx.globalAlpha = .82;
        ctx.fillRect(px-size/2, py-size/2, size, size);
      }
      ctx.globalAlpha = 1;
      ctx.fillStyle = "#d2c5fb";
      ctx.font = "12px Geist, sans-serif";
      ctx.fillText("6,500 stars  ·  " + Math.round(azimuth * 180 / Math.PI) + "° azimuth", 14, 22);
      status.textContent = "Drag to rotate · scroll to zoom";
    }

    async function load() {
      if (points || requested) { draw(); return; }
      requested = true;
      try {
        const data = await galaxyData(widget.dataset.source);
        points = data.map(([x,y,z]) => [x,y,z,Math.hypot(x,y,z)]).sort((a,b) => b[3]-a[3]);
        draw();
      } catch {
        status.textContent = "Could not load coordinates. Reopen the 3D view to retry.";
      } finally { requested = false; }
    }

    function activate(tab, focus = false) {
      const mode = tab.dataset.tab;
      tabs.forEach(item => {
        item.setAttribute("aria-selected", String(item === tab));
        item.tabIndex = item === tab ? 0 : -1;
      });
      widget.querySelectorAll("[data-panel]").forEach(panel => { panel.hidden = panel.dataset.panel !== mode; });
      if (focus) tab.focus();
      if (mode === "explorer") { video?.pause(); load(); }
      else if (video && !motionOff()) video.play().catch(() => {});
    }
    tabs.forEach((tab, index) => {
      tab.addEventListener("click", () => activate(tab));
      tab.addEventListener("keydown", event => {
        if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
          event.preventDefault();
          activate(tabs[(index + (event.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length], true);
        }
      });
    });
    canvas.addEventListener("pointerdown", event => {
      drag = [event.clientX,event.clientY];
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener("pointermove", event => {
      if (!drag) return;
      azimuth += (event.clientX-drag[0])*.01;
      elevation = Math.max(-1.5,Math.min(1.5,elevation+(event.clientY-drag[1])*.01));
      drag = [event.clientX,event.clientY]; draw();
    });
    canvas.addEventListener("pointerup", () => { drag = null; });
    canvas.addEventListener("pointercancel", () => { drag = null; });
    canvas.addEventListener("wheel", event => {
      event.preventDefault();
      zoom = Math.min(3,Math.max(.45,zoom*Math.exp(-event.deltaY*.001)));
      draw();
    }, {passive:false});
    canvas.addEventListener("keydown", event => {
      const deltas = {ArrowLeft:[-.15,0],ArrowRight:[.15,0],ArrowUp:[0,.15],ArrowDown:[0,-.15]};
      if (!(event.key in deltas)) return;
      event.preventDefault();
      const [dx,dy] = deltas[event.key];
      azimuth += dx;
      elevation = Math.max(-1.5,Math.min(1.5,elevation+dy));
      draw();
    });
    widget.querySelector("[data-reset-galaxy]").addEventListener("click", () => {
      azimuth = -.85; elevation = .5; zoom = 1; draw();
    });
    new ResizeObserver(draw).observe(canvas);
    if (!tabs.length) load();
  });

  function axes(ctx, width, height) {
    const margin = 32;
    ctx.fillStyle = "#151723"; ctx.fillRect(0,0,width,height);
    ctx.strokeStyle = "#43445c"; ctx.lineWidth = 1;
    ctx.font = "11px Geist, sans-serif"; ctx.fillStyle = "#c0bdcf";
    for(let i=0;i<=4;i++){
      const x=margin+(width-2*margin)*i/4, y=margin+(height-2*margin)*i/4;
      ctx.beginPath();ctx.moveTo(x,margin);ctx.lineTo(x,height-margin);ctx.stroke();
      ctx.beginPath();ctx.moveTo(margin,y);ctx.lineTo(width-margin,y);ctx.stroke();
      ctx.fillText(String(-2+i),x-4,height-margin+15);
      ctx.fillText(String(2-i),margin-20,y+4);
    }
    return {x:value=>margin+(value+2)/4*(width-2*margin), y:value=>height-margin-(value+2)/4*(height-2*margin),margin};
  }

  const playground = document.querySelector("[data-playground]");
  if (playground) {
    const canvas = playground.querySelector("canvas");
    const type = playground.querySelector("[data-kind]");
    const samples = playground.querySelector("[data-samples]");
    const seed = playground.querySelector("[data-seed]");
    const code = playground.querySelector("[data-code]");
    function render() {
      const n = Number(samples.value);
      const seedValue = Math.max(1, Math.min(9999, Math.trunc(Number(seed.value) || 1)));
      const random = seeded(seedValue);
      const {ctx,width,height} = setupCanvas(canvas);
      const p = axes(ctx,width,height);
      ctx.save();
      ctx.beginPath();ctx.rect(p.margin,p.margin,width-2*p.margin,height-2*p.margin);ctx.clip();
      let python = "import numpy as np\nimport glplot.pyplot as plt\n\nrng = np.random.default_rng("+seedValue+")\nplt.figure(\"Playground\")\n";
      if (type.value === "lines") {
        for (let i=0;i<n;i++){
          const a=(random()-.5)*2.5,b=(random()-.5)*2;
          ctx.strokeStyle="rgba(198,180,255,.20)";
          ctx.beginPath();ctx.moveTo(p.x(-2),p.y(-2*a+b));ctx.lineTo(p.x(2),p.y(2*a+b));ctx.stroke();
        }
        python += "a = rng.uniform(-1.25, 1.25, "+n+")\nb = rng.uniform(-1, 1, "+n+")\nplt.plot_lines(a, b, x_range=(-2, 2))\nplt.show(density=True)";
      } else {
        const bins = Array.from({length:36*36},()=>0);
        for (let i=0;i<n;i++){
          const theta=random()*Math.PI*2, r=Math.sqrt(random())*1.7;
          const x=r*Math.cos(theta),y=.76*r*Math.sin(theta)+.18*Math.sin(3*x);
          if(type.value==="scatter"){
            ctx.fillStyle="#c6b4ff9c";ctx.beginPath();ctx.arc(p.x(x),p.y(y),2,0,Math.PI*2);ctx.fill();
          } else {
            const j=Math.floor((x+2)*9),k=Math.floor((y+2)*9);
            if(j>=0&&j<36&&k>=0&&k<36) bins[k*36+j]++;
          }
        }
        if(type.value==="density"){
          const maximum=Math.max(...bins,1);
          bins.forEach((count,index)=>{
            if(!count)return;
            const u=count/maximum;
            ctx.fillStyle="hsl("+(275-45*u)+" 74% "+(23+65*u)+"%)";
            const x=-2+(index%36)/9,y=-2+Math.floor(index/36)/9;
            ctx.fillRect(p.x(x),p.y(y+1/9),(width-2*p.margin)/36+1,(height-2*p.margin)/36+1);
          });
        }
        python += "theta = rng.uniform(0, 2*np.pi, "+n+")\nr = np.sqrt(rng.random("+n+")) * 1.7\nx = r*np.cos(theta)\ny = .76*r*np.sin(theta) + .18*np.sin(3*x)\n";
        python += type.value==="scatter" ? "plt.scatter(x, y, s=6, alpha=.6)\nplt.show()" : "plt.hist2d(x, y, bins=36, range=[[-2,2],[-2,2]], cmap=\"magma\")\nplt.show()";
      }
      ctx.restore();
      code.textContent = python;
      playground.querySelector("[data-number]").textContent = n.toLocaleString();
    }
    [type,samples,seed].forEach(control=>control.addEventListener("input",render));
    playground.querySelector("[data-copy-code]").addEventListener("click",event=>copyText(code.textContent,event.currentTarget));
    new ResizeObserver(render).observe(canvas);
    render();
  }

  const query = document.querySelector("[data-linked-query]");
  if (query) {
    const canvases = [...query.querySelectorAll("canvas")];
    const random = seeded(928);
    const records = Array.from({length:900},(_,id)=>({id,a:Math.round((random()-.5)*12)/6,b:(random()-.5)*3}));
    let selection = [{x:-.7,y:.35},{x:.9,y:.25}];
    const hits = (record,point) => Math.abs(record.a*point.x+record.b-point.y)<.12*(1+Math.abs(record.a));
    function render() {
      const selected=records.filter(record=>hits(record,selection[0]));
      const other=records.filter(record=>hits(record,selection[1]));
      const shared=selected.filter(record=>hits(record,selection[1]));
      canvases.forEach((canvas,index)=>{
        const {ctx,width,height}=setupCanvas(canvas);
        const p=axes(ctx,width,height);
        const line=(record,color,width=1)=>{
          ctx.strokeStyle=color;ctx.lineWidth=width;
          ctx.beginPath();ctx.moveTo(p.x(-2),p.y(-2*record.a+record.b));ctx.lineTo(p.x(2),p.y(2*record.a+record.b));ctx.stroke();
        };
        ctx.save();ctx.beginPath();ctx.rect(p.margin,p.margin,width-2*p.margin,height-2*p.margin);ctx.clip();
        records.forEach(record=>line(record,"#a79bd013",.7));
        (index===0?selected:other).forEach(record=>line(record,index===0?"#c6b4ff55":"#a3dcd955"));
        shared.forEach(record=>line(record,"#ffcda5aa",1.2));
        const s=selection[index];ctx.strokeStyle="#fff";ctx.lineWidth=1.5;
        ctx.strokeRect(p.x(s.x-.12),p.y(s.y+.12),p.x(.24)-p.x(0),p.y(0)-p.y(.24));
        ctx.restore();
      });
      query.querySelector("[data-query-count]").textContent=selected.length+" in A · "+other.length+" in B · "+shared.length+" shared";
    }
    canvases.forEach((canvas,index)=>{
      canvas.addEventListener("pointerdown",event=>{
        const rect=canvas.getBoundingClientRect(),m=32;
        selection[index]={x:Math.max(-1.9,Math.min(1.9,4*(event.clientX-rect.left-m)/(rect.width-2*m)-2)),y:Math.max(-1.9,Math.min(1.9,2-4*(event.clientY-rect.top-m)/(rect.height-2*m)))};
        render();
      });
      canvas.addEventListener("keydown",event=>{
        const offsets={ArrowLeft:[-.1,0],ArrowRight:[.1,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]};
        if(!(event.key in offsets))return;
        event.preventDefault();
        const [dx,dy]=offsets[event.key];
        selection[index].x=Math.max(-1.9,Math.min(1.9,selection[index].x+dx));
        selection[index].y=Math.max(-1.9,Math.min(1.9,selection[index].y+dy));render();
      });
      new ResizeObserver(render).observe(canvas);
    });
    query.querySelector("[data-reset-query]").addEventListener("click",()=>{selection=[{x:-.7,y:.35},{x:.9,y:.25}];render();});
    render();
  }
})();
