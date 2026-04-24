import argparse, json, random, re, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.svm import LinearSVC

LABELS=['Utpatti Vidhi','Prayog Vidhi','Viniyog Vidhi','Adhikar Vidhi','Anuvad','Purakalp','Stuti','Ninda','Parakruti']
LABEL_DEFINITIONS={
'Utpatti Vidhi':'Introduces the topic, title, origin, or opening subject statement.',
'Prayog Vidhi':'Describes use, application, action, instruction, or how something is done.',
'Viniyog Vidhi':'Explains purpose, utility, benefit, role, or function.',
'Adhikar Vidhi':'Specifies applicable group, scope, condition, eligibility, or context.',
'Anuvad':'Restates or explains the concept directly in plain or defining language.',
'Purakalp':'Gives an example, illustration, scenario, instance, or analogy.',
'Stuti':'Praises or emphasizes positive qualities, strengths, or importance.',
'Ninda':'Criticizes, warns, or points to negative effects, harm, or drawbacks.',
'Parakruti':'Describes contrast, alternative practice, opposite tendency, or comparative behavior.'}

def extract_zip(zip_path: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)
    return out_dir / 'Paragraphs for RAG'

def read_docx_paragraphs(path: Path):
    doc=Document(str(path))
    return [' '.join(p.text.replace('\xa0',' ').split()) for p in doc.paragraphs if p.text.strip()]

def parse_key_doc(path: Path):
    rows=[]; current=None
    for text in read_docx_paragraphs(path):
        matched=False
        for label in LABELS:
            if text.lower().startswith(label.lower()):
                matched=True; current=label
                sent=re.sub(rf'^{re.escape(label)}\s*[-–:]?\s*','',text,flags=re.I).strip()
                if sent: rows.append((label,sent))
                break
        if not matched and current:
            rows.append((current,text.strip()))
    return rows

def parse_dataset(root: Path):
    rec=[]
    for fp in sorted((root/'Paragraph Key').glob('*.docx')):
        m=re.search(r'Paragraph\s+(\d+)\s+key',fp.name)
        if not m: continue
        pid=int(m.group(1))
        for sid,(lab,sent) in enumerate(parse_key_doc(fp),start=1):
            rec.append({'paragraph_id':pid,'sentence_id':sid,'sentence':sent,'label':lab})
    return pd.DataFrame(rec)

class SimpleRAGClassifier:
    def __init__(self):
        self.sup_vectorizer=TfidfVectorizer(lowercase=True,ngram_range=(1,2))
        self.ret_vectorizer=TfidfVectorizer(lowercase=True,ngram_range=(1,2))
        self.sup_model=LinearSVC()
    def fit(self,train_df):
        X=self.sup_vectorizer.fit_transform(train_df['sentence'])
        self.sup_model.fit(X,train_df['label'])
        kb=[]
        for label,definition in LABEL_DEFINITIONS.items():
            kb.append({'kind':'definition','label':label,'text':f'{label}: {definition}'})
        for _,r in train_df.iterrows():
            kb.append({'kind':'example','label':r.label,'text':f'{r.label}: {r.sentence}'})
        self.kb=pd.DataFrame(kb)
        self.ret_matrix=self.ret_vectorizer.fit_transform(self.kb['text'])
        return self
    def retrieve(self,sentence,top_k=7):
        q=self.ret_vectorizer.transform([sentence])
        scores=(q @ self.ret_matrix.T).toarray()[0]
        ids=scores.argsort()[::-1][:top_k]
        out=[]
        for idx in ids:
            row=self.kb.iloc[idx]
            out.append({'label':row['label'],'kind':row['kind'],'text':row['text'],'score':float(scores[idx])})
        return out
    def predict_one(self,sentence):
        sup=self.sup_model.predict(self.sup_vectorizer.transform([sentence]))[0]
        vote=defaultdict(float); vote[sup]+=1.2
        retrieved=self.retrieve(sentence,7)
        for item in retrieved:
            w=item['score']*(1.15 if item['kind']=='example' else 0.85)
            vote[item['label']]+=w
        label,score=max(vote.items(), key=lambda x:x[1])
        total=sum(vote.values()) or 1.0
        return {'predicted_label':label,'confidence':round(score/total,4),'supervised_label':sup,'retrieved_context':retrieved}
    def predict(self,sentences):
        return [self.predict_one(s) for s in sentences]

def split_by_paragraph(df,test_size=0.2,seed=42):
    ids=sorted(df['paragraph_id'].unique())
    random.Random(seed).shuffle(ids)
    split=int(len(ids)*(1-test_size))
    train_ids=set(ids[:split]); test_ids=set(ids[split:])
    return df[df.paragraph_id.isin(train_ids)].copy(), df[df.paragraph_id.isin(test_ids)].copy()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--zip_path',type=Path,required=True)
    ap.add_argument('--work_dir',type=Path,default=Path('work_rag'))
    ap.add_argument('--output_dir',type=Path,default=Path('outputs'))
    args=ap.parse_args()
    root=extract_zip(args.zip_path,args.work_dir)
    df=parse_dataset(root)
    train_df,test_df=split_by_paragraph(df)
    model=SimpleRAGClassifier().fit(train_df)
    preds=model.predict(test_df['sentence'].tolist())
    res=test_df.reset_index(drop=True).copy()
    res['predicted_label']=[p['predicted_label'] for p in preds]
    res['confidence']=[p['confidence'] for p in preds]
    res['supervised_label']=[p['supervised_label'] for p in preds]
    res['retrieved_context']=[json.dumps(p['retrieved_context'],ensure_ascii=False) for p in preds]
    args.output_dir.mkdir(parents=True,exist_ok=True)
    train_df.to_csv(args.output_dir/'train_sentences.csv',index=False)
    test_df.to_csv(args.output_dir/'test_sentences.csv',index=False)
    res.to_csv(args.output_dir/'test_predictions.csv',index=False)
    acc=accuracy_score(res['label'],res['predicted_label'])
    report=classification_report(res['label'],res['predicted_label'],zero_division=0)
    summary=(f'Dataset size: {len(df)} labeled sentences across {df.paragraph_id.nunique()} paragraphs\n'
             f'Train sentences: {len(train_df)}\nTest sentences: {len(test_df)}\n'
             f'Labels: {dict(Counter(df.label))}\n\nAccuracy: {acc:.4f}\n\nClassification Report:\n{report}\n')
    (args.output_dir/'evaluation_summary.txt').write_text(summary,encoding='utf-8')
    lines=[]
    for pid,g in res.groupby('paragraph_id'):
        lines.append(f'Paragraph {pid}')
        lines.append('-'*80)
        for _,row in g.iterrows():
            lines.append(f"Sentence: {row['sentence']}")
            lines.append(f"Sentence Type: {row['predicted_label']} | Confidence: {row['confidence']}")
            lines.append('')
        lines.append('')
    (args.output_dir/'predicted_output_format.txt').write_text('\n'.join(lines),encoding='utf-8')
    print(summary)
    print(f'Outputs written to: {args.output_dir.resolve()}')

if __name__=='__main__':
    main()
