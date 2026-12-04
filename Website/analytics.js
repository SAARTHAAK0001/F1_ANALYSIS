'use strict';

async function loadAnalytics() {
  const response = await fetch('analytics_data.json');
  if (!response.ok) throw new Error(`Could not load analytics_data.json (${response.status})`);
  const data = await response.json();

  const fmt = n => Number(n || 0).toLocaleString('en-US');
  const pct = n => `${Number(n || 0).toFixed(1)}%`;
  const esc = value => String(value ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));

  function table(headers, rows) {
    return `<div style="overflow-x:auto"><table class="data-table"><thead><tr>${headers.map(h => `<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.map(row => `<tr>${row.map((v, i) => `<td class="${i ? 'num' : ''}">${esc(v)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
  }

  function svgLine(selector, rows, key, label, suffix = '') {
    const el = document.querySelector(selector);
    if (!el || !rows.length) return;
    const w = 640, h = 250, p = {l:48, r:14, t:16, b:34};
    const values = rows.map(row => Number(row[key]) || 0);
    const max = Math.max(10, Math.ceil(Math.max(...values) / 10) * 10);
    const x = i => p.l + (rows.length === 1 ? 0 : i * (w-p.l-p.r)/(rows.length-1));
    const y = v => h-p.b-(v/max)*(h-p.t-p.b);
    let grid = '';
    for (let tick=0; tick<=4; tick++) {
      const value = max*tick/4;
      grid += `<line x1="${p.l}" y1="${y(value)}" x2="${w-p.r}" y2="${y(value)}" stroke="#29313b"/><text x="${p.l-8}" y="${y(value)+4}" fill="#89939f" text-anchor="end" font-size="10">${value.toFixed(0)}${suffix}</text>`;
    }
    const points = rows.map((row,i) => `${x(i)},${y(Number(row[key])||0)}`).join(' ');
    const labels = rows.filter((row,i) => i%5===0 || i===rows.length-1).map(row => {
      const i=rows.indexOf(row);
      return `<text x="${x(i)}" y="${h-10}" fill="#89939f" text-anchor="middle" font-size="10">${row.season}</text>`;
    }).join('');
    el.innerHTML = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(label)} by season">${grid}<polyline points="${points}" fill="none" stroke="#ef3340" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>${rows.map((row,i)=>`<circle cx="${x(i)}" cy="${y(Number(row[key])||0)}" r="3" fill="#f4f5f6"><title>${row.season}: ${Number(row[key]).toFixed(2)}${suffix}</title></circle>`).join('')}${labels}</svg>`;
  }

  function svgBars(selector, rows, valueKey, label, formatter = fmt) {
    const el = document.querySelector(selector);
    if (!el) return;
    if (!rows.length) { el.innerHTML = '<p class="chart-note">No data for this selection.</p>'; return; }
    const max = Math.max(1, ...rows.map(r => Number(r[valueKey]) || 0));
    el.innerHTML = rows.map(row => {
      const value = Number(row[valueKey]) || 0;
      const width = Math.max(0, Math.min(100, value/max*100));
      return `<div class="bar-item"><span class="bar-name" title="${esc(row.name)}">${esc(row.name)}</span><div class="bar-track"><div class="bar-fill" style="width:${width}%"></div></div><span class="bar-value">${esc(formatter(value))}</span></div>`;
    }).join('');
    el.setAttribute('role','img');
    el.setAttribute('aria-label',label);
  }

  function renderWeather(rows) {
    const el = document.querySelector('#weatherChart');
    if (!el) return;
    const max = Math.max(1, ...rows.map(r => Number(r.entries)||0));
    el.innerHTML = rows.map(row => {
      const countWidth = (Number(row.entries)||0)/max*100;
      return `<div class="weather-row"><div class="weather-row-head"><strong>${esc(row.name)}</strong><span>${fmt(row.entries)} entries</span></div><div class="bar-track"><div class="bar-fill" style="width:${countWidth}%"></div></div><div class="weather-rates"><span>DNF <b>${pct(row.dnf_rate)}</b></span><span>Points finish <b>${pct(row.points_finish_rate)}</b></span></div></div>`;
    }).join('');
  }

  const from = document.querySelector('#seasonFrom');
  const to = document.querySelector('#seasonTo');
  const seasons = [...data.seasons].sort((a,b)=>a.season-b.season);
  const years = seasons.map(row=>row.season);
  if (from && to) {
    from.innerHTML = years.map(year=>`<option value="${year}">${year}</option>`).join('');
    to.innerHTML = years.map(year=>`<option value="${year}">${year}</option>`).join('');
    from.value = years[0]; to.value = years[years.length-1];
  }

  function renderSeasonRange() {
    let start = Number(from?.value ?? years[0]);
    let end = Number(to?.value ?? years[years.length-1]);
    if (start > end) { [start,end] = [end,start]; if(from)from.value=String(start); if(to)to.value=String(end); }
    const selected = seasons.filter(row=>row.season>=start && row.season<=end);
    const entries = selected.reduce((sum,row)=>sum+row.entries,0);
    const dnfs = selected.reduce((sum,row)=>sum+Math.round(row.entries*row.dnf_rate/100),0);
    const pointsFinishes = selected.reduce((sum,row)=>sum+Math.round(row.entries*row.points_finish_rate/100),0);
    const totalPoints = selected.reduce((sum,row)=>sum+row.points_scored,0);
    const kpis = [
      ['Driver-race records',fmt(entries)], ['Seasons',fmt(selected.length)],
      ['Drivers',fmt(data.kpis.drivers)], ['Constructors',fmt(data.kpis.constructors)],
      ['Points finishes*',fmt(pointsFinishes)], ['DNF records*',fmt(dnfs)],
      ['Points-finish rate',pct(entries?pointsFinishes/entries*100:0)], ['Total points',fmt(totalPoints)]
    ];
    document.querySelector('#kpis').innerHTML = kpis.map(([label,value])=>`<div class="metric"><small>${label}</small><strong>${value}</strong></div>`).join('');
    const rangeLabel=document.querySelector('#rangeLabel'); if(rangeLabel)rangeLabel.textContent=`${start}–${end}`;
    svgLine('#seasonChart',selected,'dnf_rate','DNF rate','%');
    svgLine('#pointsChart',selected,'points_finish_rate','Points-finish rate','%');
    svgBars('#totalPointsChart',selected.map(r=>({name:String(r.season),value:r.points_scored})),'value','Total points by season');
    svgBars('#entriesChart',selected.map(r=>({name:String(r.season),value:r.entries})),'value','Driver-race entries by season');
  }

  const drivers=[...data.drivers].sort((a,b)=>b.points-a.points);
  const constructors=[...data.constructors].sort((a,b)=>b.points-a.points);
  const circuits=[...data.circuits].sort((a,b)=>b.dnf_rate-a.dnf_rate);
  const weather=[...data.weather].sort((a,b)=>b.entries-a.entries);

  svgBars('#driverChart',drivers,'points','Top drivers by points');
  document.querySelector('#driverTable').innerHTML=table(['Driver','Entries','Points','Podiums'],drivers.map(x=>[x.name,fmt(x.entries),fmt(x.points),fmt(x.podiums)]));
  svgBars('#constructorChart',constructors,'points','Constructor points');
  document.querySelector('#constructorTable').innerHTML=table(['Constructor','Entries','Points','Podiums'],constructors.map(x=>[x.name,fmt(x.entries),fmt(x.points),fmt(x.podiums)]));
  svgBars('#circuitChart',circuits,'dnf_rate','DNF rate by circuit',pct);
  renderWeather(weather);
  document.querySelector('#weatherTable').innerHTML=table(['Weather','Entries','DNF rate','Points finish'],weather.map(x=>[x.name,fmt(x.entries),pct(x.dnf_rate),pct(x.points_finish_rate)]));

  from?.addEventListener('change',renderSeasonRange);
  to?.addEventListener('change',renderSeasonRange);
  document.querySelector('#resetFilter')?.addEventListener('click',()=>{if(from)from.value=String(years[0]);if(to)to.value=String(years[years.length-1]);renderSeasonRange();});
  renderSeasonRange();
}

loadAnalytics().catch(error=>{
  console.error('Historical analytics failed to render:',error);
  const kpis=document.querySelector('#kpis');
  if(kpis) kpis.innerHTML=`<p class="message">Analytics could not be rendered: ${String(error.message||error)}</p>`;
});
