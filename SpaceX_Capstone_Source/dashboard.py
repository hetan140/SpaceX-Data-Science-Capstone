from pathlib import Path
import pandas as pd
from dash import Dash, dcc, html, Input, Output
import plotly.express as px
D=pd.read_csv(Path(__file__).with_name('launches.csv'))
D['LaunchSite']=D.Site.map({'C':'CCSFS SLC 40','K':'KSC LC 39A','V':'VAFB SLC 4E'})
D['OutcomeLabel']=D.Class.map({0:'No success',1:'Success'})
app=Dash(__name__)
app.layout=html.Div([html.H1('Falcon 9 landing analytics'),dcc.Dropdown(id='site',options=[{'label':s,'value':s} for s in ['ALL']+sorted(D.LaunchSite.unique())],value='ALL',clearable=False),dcc.RangeSlider(id='payload',min=0,max=16000,step=500,value=[0,16000],marks={i:str(i) for i in range(0,16001,4000)}),dcc.Graph(id='pie'),dcc.Graph(id='scatter')])
@app.callback(Output('pie','figure'),Output('scatter','figure'),Input('site','value'),Input('payload','value'))
def update(site,limits):
 d=D if site=='ALL' else D[D.LaunchSite==site]
 d=d[d.PayloadMass.between(*limits)]
 if site=='ALL': pie=px.pie(d[d.Class==1],names='LaunchSite',title='Share of successes by site')
 else: pie=px.pie(d,names='OutcomeLabel',title='Outcome share: '+site)
 return pie,px.scatter(d,x='PayloadMass',y='Class',color='Block',hover_data=['FlightNumber','LaunchSite'],title='Payload vs landing outcome')
if __name__=='__main__':app.run(debug=False)
