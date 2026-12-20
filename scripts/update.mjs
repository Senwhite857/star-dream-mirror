// 每日检测电视/电台目录源可达性: 解密 tv-sources.enc -> 检测 -> 重新加密.
// 密钥只在 Actions Secret (ENC_KEY_HEX), 仓库里只有密文.
import crypto from 'crypto'; import fs from 'fs';
const key = Buffer.from(process.env.ENC_KEY_HEX || '', 'hex');
if (key.length !== 32) { console.error('missing ENC_KEY_HEX'); process.exit(1); }
const path = 'media/tv-sources.enc';
const raw = fs.readFileSync(path);
const d = crypto.createDecipheriv('aes-256-gcm', key, raw.subarray(0,12));
d.setAuthTag(raw.subarray(raw.length-16));
const data = JSON.parse(Buffer.concat([d.update(raw.subarray(12,raw.length-16)), d.final()]).toString('utf8'));
const jobs = new Map();
const add = (url, holder) => { if (typeof url==='string' && url.startsWith('http')) {
  if (!jobs.has(url)) jobs.set(url, []); jobs.get(url).push(holder); } };
const health = {};
if (data.iptvOrgBase) add(data.iptvOrgBase + '/iptv/index.m3u', health.iptvOrg = {});
(data.radioBrowserMirrors||[]).forEach((m,i)=>add(m+'/json/stats',
  (health.radioBrowserMirrors ??= {})[String(i)] = {}));
for (const k of ['tvSources','radioSources']) for (const s of data[k]||[]) add(s.url, s);
async function check(url){
  for (const method of ['HEAD','GET']) {
    try { const r = await fetch(url,{method,redirect:'follow',
      signal:AbortSignal.timeout(12000),headers:{'User-Agent':'star-dream-mirror-checker/1.0'}});
      if (r.status>=200 && r.status<400) return true;
      if (method==='GET') return false;
    } catch(e){ if (method==='GET') return false; }
  } return false;
}
const urls=[...jobs.keys()]; let ok=0;
for (let i=0;i<urls.length;i+=6){
  const batch=urls.slice(i,i+6);
  const res=await Promise.all(batch.map(check));
  res.forEach((v,j)=>{ if(v)ok++; for(const h of jobs.get(batch[j])) h.available=v; });
}
data.health=health; data.checkedAt=new Date().toISOString();
const iv=crypto.randomBytes(12);
const c=crypto.createCipheriv('aes-256-gcm',key,iv);
const ct=Buffer.concat([c.update(JSON.stringify(data),'utf8'),c.final(),c.getAuthTag()]);
fs.writeFileSync(path,Buffer.concat([iv,ct]));
console.log(`checked ${urls.length} sources, ${ok} available`);
