import http from 'node:http';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const root = path.dirname(fileURLToPath(import.meta.url));
const port = Number(process.env.PORT || 4173);
const mime = { '.html': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.svg': 'image/svg+xml' };
const esc = (s) => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&apos;'}[c]));

async function newsFor(query) {
  const url = `https://news.google.com/rss/search?q=${encodeURIComponent(query)}&hl=en-US&gl=US&ceid=US:en`;
  const res = await fetch(url, { headers: { 'User-Agent': 'CollectiveMindPrototype/1.0' }, signal: AbortSignal.timeout(9000) });
  if (!res.ok) throw new Error(`News feed returned ${res.status}`);
  const xml = await res.text();
  return [...xml.matchAll(/<item>([\s\S]*?)<\/item>/g)].slice(0, 5).map(([, item]) => {
    const tag = (name) => (item.match(new RegExp(`<${name}>([\\s\\S]*?)<\\/${name}>`)) || [,''])[1].replace(/<!\[CDATA\[|\]\]>/g,'').trim();
    const title = tag('title');
    const link = tag('link');
    const source = tag('source');
    const date = tag('pubDate');
    return { title, link, source, date };
  }).filter(x => x.title && /^https?:\/\//i.test(x.link));
}

async function wikipediaSignal(query) {
  const headers = { 'User-Agent': 'TheCollectiveMind/1.0 (student prototype; educational use)', 'Accept': 'application/json' };
  const searchUrl = `https://en.wikipedia.org/w/api.php?action=query&list=search&srlimit=1&format=json&utf8=1&srsearch=${encodeURIComponent(query)}`;
  const searchRes = await fetch(searchUrl, { headers, signal: AbortSignal.timeout(12000) });
  if (!searchRes.ok) throw new Error(`Wikipedia topic search returned ${searchRes.status}`);
  const search = await searchRes.json();
  const title = search.query?.search?.[0]?.title;
  if (!title) throw new Error('Wikipedia has no matching article to measure. Try a more specific or better-known topic.');
  const end = new Date(); end.setUTCDate(end.getUTCDate() - 1);
  const start = new Date(end); start.setUTCDate(start.getUTCDate() - 90);
  const stamp = date => date.toISOString().slice(0, 10).replaceAll('-', '') + '00';
  const articlePath = encodeURIComponent(title.replaceAll(' ', '_'));
  const viewUrl = `https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia.org/all-access/user/${articlePath}/daily/${stamp(start)}/${stamp(end)}`;
  const viewRes = await fetch(viewUrl, { headers, signal: AbortSignal.timeout(15000) });
  if (viewRes.status === 404) throw new Error(`No page-view history is available for “${title}” yet.`);
  if (!viewRes.ok) throw new Error(`Wikimedia page-view data returned ${viewRes.status}`);
  const views = await viewRes.json();
  const points = (views.items || []).map(item => ({
    date: Date.UTC(Number(item.timestamp.slice(0,4)), Number(item.timestamp.slice(4,6))-1, Number(item.timestamp.slice(6,8))),
    value: Number(item.views || 0)
  })).filter(point => Number.isFinite(point.date));
  if (!points.length) throw new Error(`No page-view history is available for “${title}” yet.`);
  return { title, url: `https://en.wikipedia.org/wiki/${articlePath}`, points };
}

function forecast(points) {
  if (points.length < 12) return { days: null, low: null, high: null, reason: 'There is not enough recent page-view history to estimate a fade-out.' };
  const latest = points[points.length - 1];
  const cut = latest.date - 30 * 86400000;
  const month = points.filter(p => p.date >= cut);
  const baseline = Math.max(5, ...month.map(p => p.value)) * 0.2;
  if (latest.value <= baseline) return { days: 0, low: 0, high: 2, reason: 'Page views are already near their recent low.' };
  const recent = points.filter(p => p.date >= latest.date - 7 * 86400000);
  if (recent.length < 4) return { days: null, low: null, high: null, reason: 'There are too few recent points for a stable trend estimate.' };
  const t0 = recent[0].date;
  const logSlope = (sample) => {
    const xs = sample.map(p => (p.date - sample[0].date) / 86400000);
    const ys = sample.map(p => Math.log(Math.max(1, p.value)));
    const xm = xs.reduce((a,b)=>a+b,0)/xs.length, ym = ys.reduce((a,b)=>a+b,0)/ys.length;
    return xs.reduce((a,x,i)=>a+(x-xm)*(ys[i]-ym),0) / (xs.reduce((a,x)=>a+(x-xm)**2,0) || 1);
  };
  const slope = logSlope(recent);
  if (slope < -0.012) {
    const raw = Math.log(baseline / Math.max(1, latest.value)) / slope;
    if (Number.isFinite(raw) && raw >= 0 && raw <= 180) {
      const days = Math.max(1, Math.round(raw));
      return { days, low: Math.max(1, Math.floor(days * 0.6)), high: Math.max(days + 1, Math.ceil(days * 1.6)), method: 'current', reason: 'A simple exponential fade is fitted to the latest seven days of page views.' };
    }
  }

  // If the current week is not declining, use earlier declining weeks from this same article as analogs.
  const decayRates = [];
  for (let i = 30; i <= points.length - 10; i += 3) {
    const endpoint = points[i];
    const sample = points.filter(p => p.date >= endpoint.date - 7 * 86400000 && p.date <= endpoint.date);
    if (sample.length < 5) continue;
    const pastSlope = logSlope(sample);
    if (pastSlope < -0.012) decayRates.push(-pastSlope);
  }
  if (!decayRates.length) return { days: null, low: null, high: null, method: 'insufficient-history', reason: 'This article has no clear declining stretches in its recent history, so the site will not guess a duration.' };
  decayRates.sort((a,b)=>a-b);
  const quantile = q => decayRates[Math.min(decayRates.length - 1, Math.floor((decayRates.length - 1) * q))];
  const distance = Math.log(latest.value / baseline);
  const medianRate = quantile(0.5);
  const days = Math.max(1, Math.min(180, Math.round(distance / medianRate)));
  const low = Math.max(1, Math.floor(distance / quantile(0.75)));
  const high = Math.max(days + 1, Math.ceil(distance / quantile(0.25)));
  return { days, low, high, method: 'historical', analogCount: decayRates.length, reason: `The latest week is flat or rising. Based on ${decayRates.length} earlier declining stretches in this article’s 90-day history, if attention peaks around now, views may take about ${days} days to reach the recent-low range.` };
}

function demo(query) {
  const now = Date.now();
  const values = Array.from({ length: 90 }, (_, i) => {
    if (i < 58) return 2 + Math.round((Math.sin(i * 0.72) + 1) * 1.5);
    if (i < 65) return [6, 12, 24, 42, 67, 88, 100][i - 58];
    return Math.max(2, Math.round(100 * Math.exp(-0.035 * (i - 64))));
  });
  const points = values.map((value, i) => ({ date: now - (values.length - i - 1) * 86400000, value }));
  return { topic: query, mode: 'demo', generatedAt: now, news: [], points, forecast: forecast(points), note: 'Illustration only: the curve is synthetic and is not a measurement of this topic.' };
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, `http://${req.headers.host}`);
  res.setHeader('X-Content-Type-Options', 'nosniff');
  if (url.pathname === '/api/analyze') {
    const query = (url.searchParams.get('q') || '').trim().slice(0, 100);
    const mode = url.searchParams.get('mode') === 'demo' ? 'demo' : 'live';
    if (query.length < 2) { res.writeHead(400, { 'Content-Type': 'application/json' }); return res.end(JSON.stringify({ error: 'Enter a topic with at least 2 characters.' })); }
    if (mode === 'demo') { res.writeHead(200, { 'Content-Type': 'application/json' }); return res.end(JSON.stringify(demo(query))); }
    try {
      const [signal, news] = await Promise.all([wikipediaSignal(query), newsFor(query).catch(() => [])]);
      const f = forecast(signal.points);
      res.writeHead(200, { 'Content-Type': 'application/json' });
      return res.end(JSON.stringify({ topic: query, mode: 'live', generatedAt: Date.now(), points: signal.points, news, matchedPage: signal.title, matchedPageUrl: signal.url, signalName: 'Wikipedia page views', signalUrl: 'https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/reference/page-views.html', forecast: f, note: `The time series is daily human page views for the English Wikipedia article “${signal.title}” over roughly 90 days. It measures attention to this one article on Wikipedia, not all web or social activity. Headlines provide context only.` }));
    } catch (error) {
      res.writeHead(502, { 'Content-Type': 'application/json' });
      return res.end(JSON.stringify({ error: error.message || 'Live sources are temporarily unavailable.', canDemo: true }));
    }
  }
  const pathname = url.pathname === '/' ? '/index.html' : url.pathname;
  const safe = path.normalize(pathname).replace(/^([.][.][/\\])+/, '');
  try {
    const body = await readFile(path.join(root, safe));
    res.writeHead(200, { 'Content-Type': mime[path.extname(safe)] || 'application/octet-stream' }); res.end(body);
  } catch { res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' }); res.end('Not found'); }
});

server.listen(port, '127.0.0.1', () => console.log(`The Collective Mind is running at http://localhost:${port}`));
