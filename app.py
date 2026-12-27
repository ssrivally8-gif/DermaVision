from pathlib import Path
import json
import pandas as pd
import streamlit as st
from vision import *

st.set_page_config(page_title='DermaVision • HAM10000',layout='wide')
root=Path(__file__).parent/'results'
models=['CNN','MobileNetV2','Standard','Reliable']
data={m:json.loads((root/(m+'.json')).read_text()) for m in models}
report=data['Reliable']
st.markdown("""<style>
.block-container {max-width:1150px;padding-top:2.8rem}
h1,h2,h3 {letter-spacing:-.035em}
[data-testid="stMetric"] {background:#edf6f4;padding:14px;border-radius:12px}
[data-testid="stMetricValue"] {color:#085a55;font-size:1.65rem}
</style>""",unsafe_allow_html=True)
st.sidebar.title('DermaVision')
st.sidebar.caption('NATURE-INSPIRED COMPUTING')
page=st.sidebar.radio('Workspace',['Image analysis','Test results','Cuckoo Search','Study design'])
st.sidebar.divider()
st.sidebar.markdown('[HAM10000](https://doi.org/10.7910/DVN/DBW86T) · Tschandl et al. · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)')
st.sidebar.write('**HAM10000**  ·  7 categories')
st.sidebar.caption('Coursework only. Use de-identified dermoscopic research images. No clinical use.')
st.caption('DERMAVISION    /    RESEARCH DEMO')
st.title(page)
if page == 'Image analysis':
    st.info('Educational model only. It can be confidently wrong, including on unrelated images. Never use these outputs to make medical decisions.')

@st.cache_resource
def restore():
    base=backbone()
    base.load_weights(root/'base.weights.h5')
    cfg=report['config']
    net=head(cfg['units'],cfg['dropout'])
    net.load_weights(root/'Reliable.weights.h5')
    return base,net

from html import escape
import altair as alt

titles = dict(zip(models, ['Basic CNN', 'MobileNetV2', 'Standard Cuckoo Search', 'Reliability-aware search']))

def bars(items):
    """Use a shared 0–100% scale and print the exact values beside each bar."""
    rows = []
    for label, value in items:
        rows.append(f"""<div style="display:grid;grid-template-columns:minmax(95px,30%) 1fr 66px;
        gap:12px;align-items:center;margin:11px 0;font-size:15px">
        <span>{escape(label)}</span>
        <div style="background:#e5eeed;border-radius:8px;overflow:hidden">
        <div style="width:{value:.5%};height:13px;background:#09796e;border-radius:8px"></div></div>
        <b style="text-align:right;font-variant-numeric:tabular-nums">{value:.2%}</b></div>""")
    st.html(''.join(rows))

def plot(frame, horizontal, vertical, percent=False):
    series = frame.rename_axis(horizontal).reset_index().melt(
        id_vars=horizontal, var_name='Series', value_name=vertical)
    fmt = '.1%' if percent else '.3f'
    scale = alt.Scale(domain=[0,1]) if percent else alt.Scale(zero=True)
    chart = alt.Chart(series).mark_line(point=True).encode(
        x=alt.X(horizontal + ':O', axis=alt.Axis(labelAngle=0)),
        y=alt.Y(vertical + ':Q', scale=scale, axis=alt.Axis(format='.0%' if percent else '.2f')),
        color=alt.Color('Series:N', scale=alt.Scale(range=['#08766c','#b05527']),
                        legend=alt.Legend(title=None,orient='bottom')),
        tooltip=[horizontal,'Series',alt.Tooltip(vertical + ':Q',format=fmt)]
    ).properties(height=215)
    st.altair_chart(chart,width='stretch')

if page=='Image analysis':
    a,b=st.columns([1,1])
    files=sorted((root/'samples').glob('*.jpg'))
    sample=a.selectbox('Held-out sample',files,format_func=lambda p:p.stem)
    upload=b.file_uploader('Or upload a research image',type=['jpg','jpeg','png'])
    b.caption('Public demo. Images are sent to the server. Use only de-identified research images. Do not upload personal photos or patient records.')
    if upload:
        from PIL import Image
        try:
            with Image.open(upload, formats=['JPEG','PNG']) as photo:
                if photo.width*photo.height>12000000:
                    st.error('Choose an image under 12 megapixels.')
                    st.stop()
                photo.verify()
            upload.seek(0)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            st.error('Choose a valid JPEG or PNG.')
            st.stop()
        if not st.button('Analyze image',type='primary'):
            st.caption("Press Analyze image to run the model.")
            st.stop()
    try:
        x=decode(upload.getvalue() if upload else sample.read_bytes())
    except (ValueError,cv2.error):
        st.error('Cannot decode this image. Choose a valid JPEG or PNG.')
        st.stop()
    p,overlay=infer(*restore(),x,report['temperature'])
    labels=p.argmax(1)
    confidence=float(p[0].max())
    agreement=float((labels==labels[0]).mean())
    low=confidence<report['threshold']
    unstable=agreement<report['level']
    ok=not (low or unstable)
    left,right=st.columns([1,1.25])
    with left:
        st.image(x,caption='Preprocessed input • 160 × 160',width="stretch")
        if not upload:
            st.caption('HAM10000 • Tschandl et al. • CC BY-NC 4.0')
    with right:
        if ok:
            st.success('Model prediction • '+names[labels[0]])
        else:
            st.warning('Inconclusive • classification withheld for professional review')
            if low: st.write('Confidence fell below the validation threshold.')
            if unstable: st.write('Too few transformed views agreed with the original.')
        u,v=st.columns(2)
        u.metric('Calibrated confidence',f'{confidence:.1%}')
        v.metric('Agreement',f'{round(agreement*5)} / 5')
        st.caption(f"Acceptance requires ≥ {report['threshold']:.0%} confidence and ≥ {report['level']:.0%} agreement.")
        if ok:
            bars(sorted(zip(codes,p[0]),key=lambda item:-item[1]))
        if not upload:
            with st.expander('Reveal dataset label'):
                table=pd.read_csv(root/'split.csv')
                i=int(table.loc[table.image_id==sample.stem.split()[-1],'y'].iloc[0])
                st.write(names[i])
    st.subheader('How stable was the prediction?')
    for i,(col,image) in enumerate(zip(st.columns(5),variations(x))):
        col.image(image,caption=views[i],width="stretch")
        col.write('Reference' if not i else ('Agrees' if labels[i]==labels[0] else 'Changed'))
        col.caption(f'{p[i].max():.1%} confidence')
    if ok:
        with st.expander('Grad-CAM • regions influencing the top score'):
            st.image(overlay,width=320)
            st.caption('A coarse activation map, not a lesion boundary or medical explanation.')
    with st.expander('Category key'):
        st.table(pd.DataFrame({'Code':codes,'Description':names}))
elif page == 'Test results':
    scores = pd.DataFrame({titles[m]: data[m]['metrics'] for m in models}).T
    audit = pd.read_csv(root/'audit.csv').set_index('rule')
    total = int(audit.loc['All','accepted'])
    accepted = int(audit.loc['Dual check','accepted'])
    correct = int(audit.loc['Dual check','correct'])
    metrics = report['metrics']
    summary, review, scores_tab, matrix_tab, training = st.tabs(
        ['Overview', 'Uncertain cases', 'Model scores', 'Confusion matrix', 'Training'])
    with summary:
        all_correct = int(audit.loc['All','correct'])
        st.subheader(f'{all_correct:,} of {total:,} images classified correctly')
        st.caption('Overall accuracy on the same test images, before any answers were withheld.')
        with st.container(border=True):
            bars([('Basic CNN', data['CNN']['metrics']['accuracy']),
                  ('Our optimized model', metrics['accuracy'])])
        st.write(f'The optimized model got **{all_correct - int(np.trace(data["CNN"]["confusion"]))} more images right** than the basic CNN.')
        mel = report['confusion'][4]
        st.caption(f'One limitation · The model correctly identified {mel[4]} of {sum(mel)} melanoma images ({metrics["melanoma_recall"]:.2%}).')
    with review:
        st.subheader('When did the app show an answer?')
        st.write(f'It showed an answer for **{accepted:,} images** and flagged **{total-accepted:,}** for review.')
        st.write(f'An answer needed at least {report["threshold"]:.0%} confidence and agreement across {round(5*report["level"])} of 5 views.')
        if accepted:
            st.metric('Accuracy on displayed answers only',f'{correct/accepted:.2%}')
            st.write(f'Of the {accepted:,} answers shown, {correct:,} were correct and {accepted-correct:,} were wrong.')
        if audit.loc['Confidence alone','accepted']==accepted:
            st.caption('In this test, the agreement check flagged no extra images beyond the confidence check.')
        st.download_button('Download review counts', (root/'audit.csv').read_bytes(), 'audit.csv')
    with scores_tab:
        st.subheader('All four models')
        display = scores[['accuracy','precision','recall','F1']].copy()
        display.columns = ['Accuracy','Precision','Recall','F1']
        st.table(display.style.format('{:.2%}'))
        st.caption('Precision measures how often a predicted label was right. Recall measures how many real cases the model found. F1 balances the two. Each class counts equally in these three scores.')
        if data['Standard']['config']==report['config']:
            st.write('Both Cuckoo Search methods chose the same settings and tied on this test.')
        st.download_button('Download all scores',(root/'comparison.csv').read_bytes(),'comparison.csv')
    with matrix_tab:
        model = st.selectbox('Model',models,index=3,format_func=titles.get)
        st.write('Read across a row to see what the model predicted for each actual category.')
        frame = pd.DataFrame(data[model]['confusion'],index=codes,columns=codes)
        frame.index.name = 'Actual ↓'
        st.table(frame.style.apply(lambda row: ['background-color:#c6eee4;font-weight:bold' if col==row.name else '' for col in frame.columns],axis=1))
        st.caption('Green cells count correct predictions. All other cells count mistakes.')
        category=st.selectbox('Look up a category',codes,index=4,format_func=lambda key: key+' · '+names[codes.index(key)])
        st.write(f'{frame.loc[category,category]} of {frame.loc[category].sum()} images in this category were classified correctly.')
    with training:
        model = st.selectbox('Model',models,index=3,format_func=titles.get,key='training_model')
        measure = st.radio('Show',['Accuracy','Loss'],horizontal=True)
        key = measure.lower()
        history = pd.DataFrame(data[model]['history'])
        history.index += 1
        plot(history[[key,'val_'+key]].set_axis(['Training','Validation'],axis=1),'Epoch',measure,measure=='Accuracy')
        st.caption('An epoch is one pass through the training images. Validation uses separate images. '+('Higher accuracy is better.' if key=='accuracy' else 'Lower loss is better.'))
elif page == 'Cuckoo Search':
    st.write('Each nest is a combination of four training settings. The search tries new combinations and keeps the best one it finds.')
    mode = st.radio('Search method',['Reliable','Standard'],horizontal=True)
    trials = pd.read_csv(root/(mode+'.csv'))
    trials.index += 1
    cfg = data[mode]['config']
    best = trials.fitness.idxmax()
    st.write(f"**Trial {best}** reached the best score of **{trials.fitness.max():.4f}** across {len(trials)} trials.")
    st.caption('Fitness combines F1, agreement and calibration. This score is different from test accuracy.' if mode=='Reliable' else 'Fitness is the validation macro F1 score.')
    plot(trials[['best','fitness']].set_axis(['Best so far','Trial score'],axis=1),'Trial','Fitness')
    st.write('**Selected settings**')
    st.table(pd.DataFrame([{'Learning rate':f"{cfg['lr']:.6f}",'Dropout':f"{cfg['dropout']:.2%}",'Neurons':cfg['units'],'Batch size':cfg['batch']}]))
    with st.expander('How the search works and all trial scores'):
        st.write('A Lévy flight proposes new settings. A better candidate replaces its host. Each round replaces the weakest nest with a random one.')
        if mode=='Reliable':
            st.latex(r'J=0.5 F_{macro}+0.3 Agreement+0.2(1-ECE)')
            st.caption('ECE is expected calibration error. A smaller gap between confidence and accuracy improves the score.')
        st.dataframe(trials)
    st.download_button('Download trial log',trials.to_csv(index=False),mode+'.csv')
else:
    st.subheader('An Intelligent Skin Cancer Classification Framework Using Cuckoo Search Optimization and Deep Learning')
    st.write('Does adding consistency and calibration to the search objective improve reliability on unseen lesions?')
    table=pd.read_csv(root/'split.csv')
    st.subheader('Where the images went')
    counts=table.group.value_counts()
    bars([(key.title()+' · '+format(n,','),n/len(table)) for key,n in counts.items()])
    with st.expander('See counts for all seven categories'):
        st.table(pd.crosstab(table.group,table.dx,margins=True))
    st.write('Training fits the weights. Calibration fits temperature. Validation selects settings, epochs and rejection rules. Testing measures the final models. Each lesion ID stays in one partition.')
    st.write('A frozen MobileNetV2 produces features. We train a small classifier on original and flipped images. A separate CNN learns from scratch at 64 × 64. Both searches chose the same settings in this run.')
    st.markdown('[HAM10000 dataset](https://doi.org/10.7910/DVN/DBW86T) · [Base paper](https://doi.org/10.3390/app13053248)')
