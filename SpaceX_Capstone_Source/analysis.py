from pathlib import Path
import pandas as pd, numpy as np, sqlite3, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
import folium
from folium.plugins import MarkerCluster
from math import radians,sin,cos,asin,sqrt
P=Path(__file__).resolve().parent
A=P/'figures'; A.mkdir(exist_ok=True)
d=pd.read_csv(P/'launches.csv'); d['LaunchSite']=d.Site.map({'C':'CCSFS SLC 40','K':'KSC LC 39A','V':'VAFB SLC 4E'}); d['Year']=pd.to_datetime(d.Date).dt.year
coords={'CCSFS SLC 40':(28.5618571,-80.577366),'KSC LC 39A':(28.6080585,-80.6039558),'VAFB SLC 4E':(34.632093,-120.610829)}
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#334155','xtick.color':'#334155','ytick.color':'#334155','figure.facecolor':'white','axes.facecolor':'white'})
colors=['#d97742','#087e8b']
def save(name):
 plt.tight_layout(); plt.savefig(A/(name+'.png'),dpi=145,bbox_inches='tight'); plt.close()
def scatter(x,y,name,xlab,ylab):
 plt.figure(figsize=(8,3.7))
 for c in [0,1]:
  s=d[d.Class==c]; plt.scatter(s[x],s[y],label=['No success','Success'][c],c=colors[c],alpha=.75,s=33,edgecolors='white',linewidths=.3)
 plt.xlabel(xlab);plt.ylabel(ylab);plt.legend(loc='best',frameon=False);plt.grid(alpha=.15);save(name)
for x,y,n,xl,yl in [('FlightNumber','LaunchSite','flight_site','Flight number','Launch site'),('PayloadMass','LaunchSite','payload_site','Payload (kg)','Launch site'),('FlightNumber','Orbit','flight_orbit','Flight number','Orbit'),('PayloadMass','Orbit','payload_orbit','Payload (kg)','Orbit'),('FlightNumber','PayloadMass','flight_payload','Flight number','Payload (kg)')]: scatter(x,y,n,xl,yl)
for field,name in [('Orbit','orbit_rate'),('LaunchSite','site_rate')]:
 s=d.groupby(field).Class.agg(['mean','size']); plt.figure(figsize=(8,3.5)); ax=(s['mean']*100).plot.bar(color=colors[1],rot=25);ax.set_ylabel('Success rate (%)');ax.set_ylim(0,115);ax.bar_label(ax.containers[0],labels=[f'{a:.0%}\nn={b}' for a,b in zip(s['mean'],s['size'])],fontsize=8); save(name)
y=d.groupby('Year').Class.agg(['mean','size']);plt.figure(figsize=(8,3.5));plt.plot(y.index,y['mean']*100,'o-',color=colors[1]);plt.ylim(-5,105);plt.ylabel('Success rate (%)');plt.xlabel('Year');plt.grid(alpha=.2);save('year')
# SQL
con=sqlite3.connect(':memory:');d.to_sql('SPACEX',con,index=False)
queries={'sites':'SELECT LaunchSite, COUNT(*) AS launches, SUM(Class) AS successes, ROUND(100.0*AVG(Class),1) AS rate FROM SPACEX GROUP BY LaunchSite ORDER BY rate DESC','payload':'SELECT ROUND(SUM(PayloadMass),1) AS total_kg, ROUND(AVG(PayloadMass),1) AS mean_kg, MIN(PayloadMass) AS min_kg, MAX(PayloadMass) AS max_kg FROM SPACEX','outcomes':'SELECT Outcome, COUNT(*) AS n FROM SPACEX GROUP BY Outcome ORDER BY n DESC','first':'SELECT MIN(Date) AS first_ground_success FROM SPACEX WHERE Outcome=\'True RTLS\'','range':'SELECT MIN(PayloadMass) AS min_kg, MAX(PayloadMass) AS max_kg FROM SPACEX WHERE Outcome=\'True ASDS\'','rank':'SELECT Block, COUNT(*) AS launches, SUM(Class) AS success FROM SPACEX GROUP BY Block ORDER BY success DESC','month':'SELECT substr(Date,6,2) AS month, COUNT(*) AS failures FROM SPACEX WHERE Class=0 GROUP BY month ORDER BY failures DESC','heavy':'SELECT FlightNumber, Date, LaunchSite, PayloadMass FROM SPACEX WHERE PayloadMass=(SELECT MAX(PayloadMass) FROM SPACEX)'}
results={k:pd.read_sql_query(v,con) for k,v in queries.items()}
# Models: use only selected mission attributes, no postflight outcomes.
X=d[['FlightNumber','PayloadMass','Orbit','LaunchSite','Flights','Block']]; target=d.Class
Xtr,Xte,ytr,yte=train_test_split(X,target,test_size=.2,random_state=42,stratify=target)
prep=ColumnTransformer([('numeric',StandardScaler(),['FlightNumber','PayloadMass','Flights','Block']),('category',OneHotEncoder(handle_unknown='ignore'),['Orbit','LaunchSite'])]);cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
models={'Logistic regression':(LogisticRegression(max_iter=2000),{'model__C':[.1,1,10]}),'SVM':(SVC(),{'model__C':[.1,1,10],'model__kernel':['linear','rbf']}),'Decision tree':(DecisionTreeClassifier(random_state=42),{'model__max_depth':[2,3,5,None]}),'KNN':(KNeighborsClassifier(),{'model__n_neighbors':[3,5,7,9]})}
rows=[]; matrices={}; predictions={}
for name,(model,grid) in models.items():
 g=GridSearchCV(Pipeline([('prep',prep),('model',model)]),grid,cv=cv,scoring='accuracy');g.fit(Xtr,ytr);pred=g.predict(Xte);rows.append([name,g.best_score_,accuracy_score(yte,pred),balanced_accuracy_score(yte,pred),str(g.best_params_)]);matrices[name]=confusion_matrix(yte,pred);predictions[name]=pred
scores=pd.DataFrame(rows,columns=['Model','CV','Test','Balanced','Parameters']);best=scores.sort_values('CV',ascending=False,kind='stable').iloc[0].Model
plt.figure(figsize=(8,3.5)); x=np.arange(len(scores));plt.bar(x-.18,scores.CV*100,.36,label='5-fold CV',color='#7895a8');plt.bar(x+.18,scores.Test*100,.36,label='Test',color=colors[1]);plt.xticks(x,scores.Model,rotation=10);plt.ylim(0,105);plt.ylabel('Accuracy (%)');plt.legend(frameon=False);save('models')
plt.figure(figsize=(5.5,3.6));m=matrices[best];plt.imshow(m,cmap='Blues');plt.xticks([0,1],['No success','Success']);plt.yticks([0,1],['No success','Success']);plt.xlabel('Predicted');plt.ylabel('Actual');
for i in range(2):
 for j in range(2):plt.text(j,i,str(m[i,j]),ha='center',va='center',color='white' if m[i,j]>m.max()/2 else '#102840',fontsize=20)
save('matrix')
# Folium: source coordinates, actual markers and launch records.
fmap=folium.Map(location=[32,-98],zoom_start=4); cluster=MarkerCluster(name='Launch records').add_to(fmap)
for site,(lat,lon) in coords.items():
 sub=d[d.LaunchSite==site];folium.Marker([lat,lon],tooltip=site,popup=f'{site}: {len(sub)} launches; {sub.Class.sum()} successes',icon=folium.Icon(color='blue')).add_to(fmap)
 for r in sub.itertuples():folium.Marker([lat,lon],popup=f'Flight {r.FlightNumber} | {r.Date} | class {r.Class}',icon=folium.Icon(color='green' if r.Class else 'red')).add_to(cluster)
def hav(a,b):
 p,q=map(radians,a);r,s=map(radians,b);return 6371*2*asin(sqrt(sin((r-p)/2)**2+cos(p)*cos(r)*sin((s-q)/2)**2))
dist=hav(coords['CCSFS SLC 40'],coords['KSC LC 39A']);folium.PolyLine([coords['CCSFS SLC 40'],coords['KSC LC 39A']],tooltip=f'{dist:.2f} km straight line').add_to(fmap);folium.LayerControl().add_to(fmap);fmap.save(P/'launch_map.html')
# Static coordinate views for PDF, not screenshots of the map.
fig,ax=plt.subplots(figsize=(8,3.5));
for site,(lat,lon) in coords.items():
 sub=d[d.LaunchSite==site];ax.scatter(lon,lat,s=80+len(sub)*4,c=colors[1],alpha=.75);ax.annotate(f'{site}\n{int(sub.Class.sum())}/{len(sub)} successes',(lon,lat),xytext=(6,9 if site!='KSC LC 39A' else -35),textcoords='offset points',fontsize=9)
ax.set_xlim(-125,-72);ax.set_ylim(25,39);ax.set_xlabel('Longitude');ax.set_ylabel('Latitude');ax.grid(alpha=.2);save('map')
plt.figure(figsize=(7,3.6)); a,b=coords['CCSFS SLC 40'],coords['KSC LC 39A'];plt.plot([a[1],b[1]],[a[0],b[0]],'o-',color=colors[1]);plt.annotate('SLC 40',(a[1],a[0]),xytext=(-50,7),textcoords='offset points');plt.annotate('LC 39A',(b[1],b[0]),xytext=(6,0),textcoords='offset points');plt.text(np.mean([a[1],b[1]]),np.mean([a[0],b[0]]),f'{dist:.2f} km',ha='left',va='bottom');plt.xlabel('Longitude');plt.ylabel('Latitude');plt.grid(alpha=.2);save('proximity')
site=d.groupby('LaunchSite').Class.sum();plt.figure(figsize=(6.4,3.5));plt.pie(site,labels=site.index,autopct='%1.1f%%',colors=['#087e8b','#6c8da3','#e4ad63']);save('pie')
sub=d[d.LaunchSite=='KSC LC 39A'];plt.figure(figsize=(6.4,3.5));plt.pie([sum(sub.Class==1),sum(sub.Class==0)],labels=['Success','No success'],autopct='%1.1f%%',colors=colors[::-1]);save('pie_site')
plt.figure(figsize=(8,3.5));
for site,g in d.groupby('LaunchSite'):plt.scatter(g.PayloadMass,g.Class,alpha=.65,label=site)
plt.yticks([0,1],['No success','Success']);plt.xlabel('Payload (kg)');plt.legend(frameon=False);save('dash_scatter')
if __name__=='__main__':
 print('Total',len(d),d.Class.sum(), 'Distance',dist);print(scores.to_string(index=False));print(best,matrices[best]);print(y);print('\n'.join(k+'\n'+v.to_string(index=False) for k,v in results.items()))
