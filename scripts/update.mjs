// 每小时分工检测电视/电台目录源: 解密 tv-sources.enc -> 按组检测 -> 重新加密.
// 用法: node scripts/update.mjs [jpkr|cn|global|all]  (默认 all)
// 只整包拉目录文件数台数, 不逐台探测频道域名. 密钥只在 Actions Secret.
import crypto from 'crypto'; import fs from 'fs';
const group = process.argv[2] || 'all';
const key = Buffer.from(process.env.ENC_KEY_HEX || '', 'hex');
if (key.length !== 32) { console.error('missing ENC_KEY_HEX'); process.exit(1); }
const path = 'media/tv-sources.enc';
const raw = fs.readFileSync(path);
const d = crypto.createDecipheriv('aes-256-gcm', key, raw.subarray(0,12));
d.setAuthTag(raw.subarray(raw.length-16));
const data = JSON.parse(Buffer.concat([d.update(raw.subarray(12,raw.length-16)), d.final()]).toString('utf8'));
const inGroup = s => group === 'all' || (s.region || 'global') === group;
const jobs = new Map();
const add = (url, holder, isCatalogue) => { if (typeof url==='string' && url.startsWith('http')) {
  if (!jobs.has(url)) jobs.set(url, []); jobs.get(url).push({holder, isCatalogue}); } };
if (group === 'all' || group === 'global') {
  const health = data.health || {};
  if (data.iptvOrgBase) add(data.iptvOrgBase + '/iptv/index.m3u', health.iptvOrg = {}, true);
  (data.radioBrowserMirrors||[]).forEach((m,i)=>add(m+'/json/stats',
    (health.radioBrowserMirrors ??= {})[String(i)] = {}, false));
  data.health = health;
}
for (const s of data.tvSources||[]) if (inGroup(s)) add(s.url, s, true);
if (group === 'all' || group === 'global')
  for (const s of data.radioSources||[]) add(s.url, s, true);
async function check(url, isCatalogue){
  try {
    const r = await fetch(url,{redirect:'follow',
      signal:AbortSignal.timeout(20000),headers:{'User-Agent':'star-dream-mirror-checker/2.0'}});
    if (!(r.status>=200 && r.status<400)) return {ok:false,count:0};
    if (!isCatalogue) return {ok:true,count:0};
    const text = await r.text();
    const count = (text.match(/^#EXTINF/gm) || []).length;
    return {ok: count > 0, count};
  } catch(e){ return {ok:false,count:0}; }
}
const urls=[...jobs.keys()]; let ok=0;
const now = new Date().toISOString();
for (let i=0;i<urls.length;i+=6){
  const batch=urls.slice(i,i+6);
  const res=await Promise.all(batch.map(u=>check(u, jobs.get(u).some(h=>h.isCatalogue))));
  res.forEach((v,j)=>{ if(v.ok)ok++;
    for(const {holder,isCatalogue} of jobs.get(batch[j])){
      holder.available=v.ok; holder.checkedAt=now;
      if(isCatalogue && v.count>0) holder.channelCount=v.count;
    }});
}
data.checkedAt=now;
const iv=crypto.randomBytes(12);
const c=crypto.createCipheriv('aes-256-gcm',key,iv);
const ct=Buffer.concat([c.update(JSON.stringify(data),'utf8'),c.final(),c.getAuthTag()]);
fs.writeFileSync(path,Buffer.concat([iv,ct]));
console.log(`group=${group} checked ${urls.length} sources, ${ok} available`);
