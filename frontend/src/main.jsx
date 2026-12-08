import React, { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';
import './workspace.css';
import { api } from './api';
import Analysis from './Analysis';

const LABELS = {bus:'Bus', car:'Voiture', cyclist:'Vélo / cycliste', motorcycle:'Moto', pedestrian:'Piéton', traffic_light:'Feu de circulation', traffic_sign:'Panneau routier', no_obstacle:'Pas d’obstacle', obstacle:'Obstacle'};
const percent = n => `${(n * 100).toFixed(1)} %`;
function Comparison({metrics}) {
  const [task,setTask]=useState('binary'),[model,setModel]=useState(null);
  if(!metrics)return <p>Chargement des métriques…</p>;
  const data=metrics.tasks[task], chosen=model||data.selected, score=data.models[chosen].test;
  return <><div className="section-top"><div><p className="eyebrow">Évaluation scientifique</p><h2>Comparer les modèles</h2><p className="muted">Résultats réels de SVM, Random Forest et k-NN.</p></div></div>
    <div className="mode-switch"><button className={task==='binary'?'active':''} onClick={()=>{setTask('binary');setModel(null);}}>Obstacle oui / non</button><button className={task==='obstacle_type'?'active':''} onClick={()=>{setTask('obstacle_type');setModel(null);}}>Les 7 types d’obstacles</button></div>
    <div className="info">Sélection sur le F1 macro de <strong>validation</strong>, puis évaluation sur le <strong>test</strong>. Modèle retenu : <strong>{data.selected}</strong>.</div>
    <div className="panel table-scroll"><table><caption>Comparaison · {task==='binary'?'classification binaire':'types d’obstacles'}</caption><thead><tr><th>Modèle</th><th>F1 macro validation</th><th>Accuracy test</th><th>Précision test¹</th><th>Rappel test¹</th><th>F1 macro test</th></tr></thead><tbody>{Object.entries(data.models).map(([name,r])=><tr key={name} className={name===data.selected?'selected-row':''}><th>{name}{name===data.selected&&<span className="tag">Retenu</span>}</th><td>{percent(r.validation.f1_macro)}</td><td>{percent(r.test.accuracy)}</td><td>{percent(r.test.report['macro avg'].precision)}</td><td>{percent(r.test.report['macro avg'].recall)}</td><td>{percent(r.test.f1_macro)}</td></tr>)}</tbody></table><p className="small">¹ Moyennes macro : chaque classe a le même poids. Les types sont évalués sur les vrais obstacles.</p></div>
    <div className="panel"><div className="panel-heading"><h3>Comprendre les erreurs</h3><label>Modèle examiné<select value={chosen} onChange={e=>setModel(e.target.value)}>{Object.keys(data.models).map(n=><option key={n}>{n}</option>)}</select></label></div>
      <p className="muted">Matrice de confusion : lignes = classes réelles ; colonnes = prédictions.</p>
      <div className="table-scroll"><table className="matrix"><thead><tr><th>Réel / prédit</th>{data.labels.map(c=><th key={c}>{LABELS[c]}</th>)}</tr></thead><tbody>{score.confusion_matrix.map((row,i)=><tr key={i}><th>{LABELS[data.labels[i]]}</th>{row.map((v,j)=><td key={j} style={{background:i===j?'#d9f0eb':v?'#fff0de':'#f6f8fb',fontWeight:v?700:400}}>{v}</td>)}</tr>)}</tbody></table></div>
      <h4>Principales confusions</h4><ul className="confusions">{score.most_confused.map((c,i)=><li key={i}>{LABELS[c.actual]} classé comme {LABELS[c.predicted]} <strong>{c.count} images</strong></li>)}</ul>
      <p className="small">Les contours similaires, les cadrages et les changements de source peuvent contribuer à ces erreurs. Ce sont des hypothèses d’analyse.</p>
    </div>
    <div className="panel table-scroll"><h3>Résultats par classe · {chosen}</h3><table><thead><tr><th>Classe</th><th>Précision</th><th>Rappel</th><th>F1</th><th>Images test</th></tr></thead><tbody>{data.labels.map(c=>{const r=score.report[c];return <tr key={c}><th>{LABELS[c]}</th><td>{percent(r.precision)}</td><td>{percent(r.recall)}</td><td>{percent(r['f1-score'])}</td><td>{r.support}</td></tr>;})}</tbody></table><p className="small">F1 pondéré : {percent(score.report['weighted avg']['f1-score'])}. Accuracy de la chaîne complète binaire + type : {percent(metrics.end_to_end.accuracy)}.</p></div>
    <div className="info"><strong>Limites de l’évaluation</strong><ul>{metrics.limitations.map(l=><li key={l}>{l}</li>)}</ul></div>
  </>;
}

function ExpandedComparison({data}) {
  const [task, setTask] = useState('binary');
  if (!data) return null;
  const result = data.tasks[task];
  return <section className="expanded-benchmark">
    <div className="section-top"><p className="eyebrow">Expanded benchmark</p><h2>Compare eight model families</h2><p className="muted">96 configurations across two tasks. Rankings use validation results.</p></div>
    <div className="mode-switch"><button className={task==='binary'?'active':''} onClick={()=>setTask('binary')}>Obstacle yes / no</button><button className={task==='obstacle_type'?'active':''} onClick={()=>setTask('obstacle_type')}>Seven types</button></div>
    <div className="info">Selected model: <strong>{result.winner.model}</strong>. Final test: macro F1 {percent(result.winner_test.f1_macro)}, accuracy {percent(result.winner_test.accuracy)}. Other families stay on validation so the test set remains independent.</div>
    <div className="panel table-scroll"><table><caption>Best configuration per family</caption><thead><tr><th>Model</th><th>Validation macro F1</th><th>Validation accuracy</th><th>Training time</th></tr></thead><tbody>{result.family_winners.map(row=><tr key={row.model} className={row.model===result.winner.model?'selected-row':''}><th>{row.model}{row.model===result.winner.model&&<span className="tag">Selected</span>}</th><td>{percent(row.validation_f1_macro)}</td><td>{percent(row.validation_accuracy)}</td><td>{row.fit_seconds.toFixed(2)} s</td></tr>)}</tbody></table><p className="small">Each family is tuned on validation by macro F1, then accuracy. Only the winner is retrained and evaluated on the test set.</p></div>
  </section>;
}

function Dataset({metrics}) {
  if(!metrics)return <p>Chargement des données…</p>;
  const d=metrics.dataset,classes=Object.keys(d.counts.train);
  return <><div className="section-top"><div><p className="eyebrow">Données & méthode</p><h2>Un pipeline lisible</h2><p className="muted">Des images réelles, des partitions séparées, une comparaison reproductible.</p></div></div>
    <div className="pipeline-cards">{[['Images RGB','128 × 128 pixels'],['HOG + HSV','Contours et couleurs'],['StandardScaler','Ajusté sur train'],['3 modèles','Sélection sur validation']].map(([a,b])=><div className="panel" key={a}><h3>{a}</h3><p>{b}</p></div>)}</div>
    <div className="panel table-scroll"><h3>Répartition effective des images</h3><p className="muted">Train sur disque = entraînement + validation. La validation est prélevée par groupes entiers.</p><table><thead><tr><th>Classe</th><th>Train sur disque</th><th>Entraînement effectif</th><th>Validation</th><th>Test</th><th>Groupes test</th></tr></thead><tbody>{classes.map(c=><tr key={c}><th>{LABELS[c]}{['traffic_light','traffic_sign'].includes(c)&&<span className="tag">Ajout</span>}</th><td>{d.counts.train[c]+d.counts.validation[c]}</td>{['train','validation','test'].map(s=><td key={s}>{d.counts[s][c]}</td>)}<td>{d.group_counts.test[c]}</td></tr>)}</tbody></table></div>
    <div className="work-grid"><div className="panel"><h3>Contrôles des données</h3><ul className="checks"><li>{d.exact_duplicates} doublon exact</li><li>{d.source_group_overlap} groupe partagé entre partitions</li><li>{d.excluded.length} image illisible exclue</li><li>{d.near_pairs_grouped.length} paires proches maintenues dans leurs groupes</li></ul><p className="small">Les contrôles couvrent les relations connues. Ils ne certifient pas l’indépendance de toutes les photographies.</p></div><div className="panel"><h3>Les nouvelles classes</h3><p>Feux et panneaux proviennent de <a href="https://www.kaggle.com/datasets/andrewmvd/road-sign-detection/versions/1" target="_blank" rel="noreferrer">Road Sign Detection sur Kaggle</a> (licence annoncée CC0).</p><p>Les fonds négatifs ont été examinés visuellement. Ils permettent d’apprendre « pas d’obstacle » sur des zones sans objet cible.</p><p className="small">Feux : 115 train / 29 test ; panneaux : 820 / 205. Les deux ratios sont proches de 80/20. Les feux restent sous-représentés : pondérer les classes ne remplace pas de nouvelles images variées.</p></div></div>
  </>;
}

function App(){
  const [tab,setTab]=useState('test'),[health,setHealth]=useState(null),[metrics,setMetrics]=useState(null),[expanded,setExpanded]=useState(null),[examples,setExamples]=useState([]),[error,setError]=useState('');
  async function load(){setError('');try{const [h,m,x,e]=await Promise.all([api('/api/health'),api('/api/metrics'),api('/api/expanded-metrics'),api('/api/examples')]);setHealth(h);setMetrics(m);setExpanded(x);setExamples(e);}catch(e){setError(e.message);}}
  useEffect(()=>{load();},[]);
  const navigation = [
    ['test','Test an image','Test'],
    ['metrics','Compare models','Models'],
    ['data','Dataset and method','Data']
  ];
  return <div className="app-shell">
    <a className="skip-link" href="#main">Aller au contenu</a>
    <header className="studio-header">
      <nav aria-label="Navigation principale">{navigation.map(([id,label,short])=>
        <button key={id} aria-label={label} aria-current={tab===id?'page':undefined} onClick={()=>setTab(id)}>
          <span>{short}</span>
        </button>)}</nav>
      <span className="status"><i className={health?'ready':''}/>{health?'Modèles chargés':error?'Connexion indisponible':'Connexion en cours…'}</span>
    </header>
    <main id="main" className="app-main">
      {error&&<div className="error" role="alert">{error} <button onClick={load}>Réessayer</button></div>}
      <div hidden={tab!=='test'} className="analysis-page"><Analysis visible={tab==='test'} examples={examples} health={health} labels={LABELS}/></div>
      {tab!=='test'&&<section className="dashboard-main" key={tab}>{tab==='metrics'?<><Comparison metrics={metrics}/><ExpandedComparison data={expanded}/></>:<Dataset metrics={metrics}/>}</section>}
    </main>
  </div>;
}

createRoot(document.getElementById('root')).render(<App/>);
