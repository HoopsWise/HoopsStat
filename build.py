import pandas as pd, numpy as np, json, math
CONF={1:'America East',2:'ACC',3:'Atlantic 10',4:'Big East',5:'Big Sky',6:'Big South',7:'Big Ten',8:'Big 12',9:'Big West',10:'CAA',11:'CUSA',12:'Ivy',13:'MAAC',14:'MAC',16:'MEAC',18:'MVC',19:'NEC',20:'OVC',21:'Pac-12',22:'Patriot',23:'SEC',24:'SoCon',25:'Southland',26:'SWAC',27:'Sun Belt',29:'WCC',30:'UAC',44:'Mountain West',45:'Horizon',46:'ASUN',47:'Summit',49:'Summit',62:'American'}
D='data/'
# conference logos aren't in the data: try likely file names and keep only the ones that exist
SLUGS={'ACC':'acc','America East':'america_east','American':'american','ASUN':'atlantic_sun asun','Atlantic 10':'atlantic_10','Big 12':'big_12','Big East':'big_east','Big Sky':'big_sky','Big South':'big_south','Big Ten':'big_ten','Big West':'big_west','CAA':'caa colonial','CUSA':'conference_usa','Horizon':'horizon','Ivy':'ivy','MAAC':'maac metro_atlantic','MAC':'mid_american mac','MEAC':'meac','Mountain West':'mountain_west','MVC':'missouri_valley mvc','NEC':'northeast nec','OVC':'ohio_valley','Pac-12':'pac_12','Patriot':'patriot','SEC':'sec','SoCon':'southern','Southland':'southland','Summit':'summit summit_league','Sun Belt':'sun_belt','SWAC':'swac','UAC':'uac wac','WCC':'wcc west_coast'}
def find_conf_logos():
    import urllib.request
    found={}
    for name,slugs in SLUGS.items():
        for slug in slugs.split():
            url=f'https://a.espncdn.com/i/teamlogos/ncaa_conf/500/{slug}.png'
            try:
                urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=10); found[name]=url; break
            except Exception: pass
    print('conference logos found:',len(found),'missing:',sorted(set(SLUGS)-set(found)))
    return found
import os, urllib.request, time
os.makedirs('data',exist_ok=True); os.makedirs('site',exist_ok=True)
BASE='https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_'
def fetch(url,path):
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(url,path); return
        except Exception:
            if attempt==2: raise
            time.sleep(30)
for g,s_ in [('mens','mbb'),('womens','wbb')]:
    b=BASE+g+'_college_basketball_'
    for name,tail in [('pbp','pbp/play_by_play_2027'),('player','player_boxscores/player_box_2027'),('team','team_boxscores/team_box_2027'),('sched',f'schedules/{s_}_schedule_2027'),('rosters','rosters/rosters_2027')]:
        fetch(b+tail+'.parquet',f'data/{g}_{name}.parquet')
def r(x,n=1): return None if x is None or not np.isfinite(x) else round(float(x),n)
CONF_LOGOS=find_conf_logos()
def build_lineups(pb, bx, halves):
    """pb: play-by-play rows, bx: player box rows. Returns {team:{lineup tuple:[pf,pa,poss_off,poss_def]}}, minutes check, coverage."""
    L=1200 if halves else 600
    st={}
    for g_,t_,a_,s_ in zip(bx.game_id,bx.team_id,bx.athlete_id,bx.starter):
        if s_==True and a_==a_: st.setdefault(int(g_),{}).setdefault(int(t_),set()).add(int(a_))
    pb=pb.sort_values(['game_id','period_number','order_index'],kind='stable')
    units={}; secs={}; kept=0; total=0; games=set()
    cur_g=None
    cols=[pb[c].tolist() for c in ['game_id','period_number','clock_display_value','type_text','text','team_id','athlete_id_1','scoring_play','score_value','offense_team_id','possession_number','home_team_id','away_team_id']]
    def clock(c):
        a,_,b=str(c).partition(':')
        try: return int(a)*60+float(b) if b else float(a)
        except ValueError: return None
    def flush(poss):
        nonlocal kept,total
        # poss: (offense team, lineup at the end of it for each side, points by team)
        off,on,pts=poss
        total+=1
        if len(on)!=2 or off not in on or any(len(v)!=5 for v in on.values()): return
        kept+=1; games.add(cur_g)
        for t_,five in on.items():
            d=next(k for k in on if k!=t_)
            u=units.setdefault(t_,{}).setdefault(five,[0,0,0,0])
            u[0]+=pts.get(t_,0); u[1]+=pts.get(d,0); u[2+(t_!=off)]+=1
    poss=None; key=None
    for g_,per,clk,typ,txt,tid,a1,sp,sv,off,pn,h,a in zip(*cols):
        if g_!=cur_g:
            if poss: flush(poss)
            poss=None; key=None; cur_g=g_
            start=st.get(int(g_),{}); floor={int(h):set(start.get(int(h),())),int(a):set(start.get(int(a),()))}
            last_p=None
        now=clock(clk)
        if per!=last_p: last_p=per; last=L if (per<=(2 if halves else 4)) else 300
        if now is not None and now<=last:
            for t_,s_ in floor.items():
                if len(s_)==5:
                    for x in s_: secs[(int(g_),x)]=secs.get((int(g_),x),0)+last-now
            last=now
        if typ=='Substitution':
            if tid==tid and a1==a1 and int(tid) in floor:
                if 'subbing in' in str(txt): floor[int(tid)].add(int(a1))
                elif 'subbing out' in str(txt): floor[int(tid)].discard(int(a1))
            continue
        if pn!=pn or off!=off: continue
        k=(g_,per,pn,off)
        if k!=key:
            if poss: flush(poss)
            key=k; poss=[int(off),{},{}]
        poss[1]={t_:tuple(sorted(s_)) for t_,s_ in floor.items()}
        if sp==True and tid==tid: poss[2][int(tid)]=poss[2].get(int(tid),0)+int(sv)
    if poss: flush(poss)
    return units,secs,(kept,total,len(games))
def build_extras(g, out, pbp_path, player_path, sched, m, X, fit, lt, lc, ix, q, through):
    """Writes {g}-games.json (upcoming slate and a walk-forward record) and {g}-lineups.json (on/off and five-player units)."""
    # upcoming games, next 8 days
    end=str((pd.Timestamp(through)+pd.Timedelta(days=8)).date())
    up=[]
    for x in sched.drop_duplicates('game_id').to_dict('records'):
        day=str(x['game_date'])[:10]
        if not (through<day<=end) or x.get('status_type_completed')==True: continue
        h,a=x.get('home_id'),x.get('away_id')
        if pd.isna(h) or pd.isna(a) or int(h) not in ix or int(a) not in ix: continue
        up.append([day,str(x.get('start_date')) if x.get('time_valid')!=False else '',ix[int(h)],ix[int(a)],int(x.get('neutral_site')==True)])
    up.sort(key=lambda z:(z[0],z[1]))
    # record: each of the last 14 days is predicted using only games played before that day
    dates=m.date; rec=[]
    days=sorted(dates.unique())[-14:]
    for day in days:
        tr=(dates<day).values; te=(dates==day).values
        d=m[te][['game_id','team_id','opponent_team_id','team_home_away','poss','team_score','opponent_team_score']].copy()
        d['pred']=X[te]@fit(tr,lt,lc)*d.poss/100
        for _,gm in d.groupby('game_id'):
            if len(gm)!=2: continue
            gm=gm.sort_values('team_home_away',ascending=False)  # home row first
            h,a=gm.iloc[0],gm.iloc[1]
            rec.append([str(pd.Timestamp(day).date()),ix[int(h.team_id)],ix[int(a.team_id)],round(float(h.pred-a.pred),1),int(h.team_score),int(a.team_score)])
    open(f'{out}/{g}-games.json','w').write(json.dumps(dict(up=up,rec=rec),separators=(',',':')))
    # every team's full season schedule
    boxed=set(m.game_id.astype(int)); txt=lambda v:'' if v is None or (isinstance(v,float) and v!=v) else str(v)
    full={}
    for x in sched.drop_duplicates('game_id').sort_values('start_date').to_dict('records'):
        st={'STATUS_FINAL':1,'STATUS_POSTPONED':2,'STATUS_CANCELED':3,'STATUS_SUSPENDED':2}.get(x.get('status_type_name'),0)
        day=str(x['game_date'])[:10]; tip=txt(x.get('start_date')) if x.get('time_valid')!=False else ''
        sides=[('home','away',1),('away','home',-1)]
        for me,them,loc in sides:
            i=x.get(me+'_id'); o=x.get(them+'_id')
            if pd.isna(i) or int(i) not in ix: continue
            opp=ix[int(o)] if not pd.isna(o) and int(o) in ix else txt(x.get(them+'_location'))
            score=[int(x[me+'_score']),int(x[them+'_score'])] if st==1 and not pd.isna(x.get(me+'_score')) else [None,None]
            gid=int(x['game_id'])
            full.setdefault(ix[int(i)],[]).append([day,tip,opp,0 if x.get('neutral_site')==True else loc,st,*score,gid if gid in boxed else 0,txt(x.get('broadcast'))])
    open(f'{out}/{g}-schedule.json','w').write(json.dumps(full,separators=(',',':')))
    # lineups
    pb=pd.read_parquet(pbp_path,columns=['game_id','period_number','order_index','clock_display_value','type_text','text','team_id','athlete_id_1','scoring_play','score_value','offense_team_id','possession_number','home_team_id','away_team_id'])
    bx=pd.read_parquet(player_path).drop_duplicates(['game_id','athlete_id'])
    units,_,cov=build_lineups(pb,bx,g=='mens')
    pix={(int(a_),int(b_)):k for k,(a_,b_) in enumerate(zip(q.athlete_id,q.team_id))}
    res={}
    for team,us in units.items():
        if team not in ix: continue
        tot=[0,0,0,0]; on={}; five=[]
        for ids,v in us.items():
            tot=[a_+b_ for a_,b_ in zip(tot,v)]
            ks=[pix.get((a_,team)) for a_ in ids]
            for k in ks:
                if k is not None: on[k]=[a_+b_ for a_,b_ in zip(on.get(k,[0,0,0,0]),v)]
            if None not in ks and v[2]+v[3]>=30: five.append(ks+v)
        five.sort(key=lambda z:-(z[7]+z[8]))
        res[ix[team]]=dict(t=tot,p=on,l=five[:10])
    open(f'{out}/{g}-lineups.json','w').write(json.dumps(dict(cov=round(100*cov[0]/cov[1],1),teams=res),separators=(',',':')))
    print(g,'extras: upcoming',len(up),'record games',len(rec),'winners',round(100*np.mean([(r_[3]>0)==(r_[4]>r_[5]) for r_ in rec]),1),'margin miss',round(float(np.mean([abs(r_[3]-(r_[4]-r_[5])) for r_ in rec])),1),'lineup cov',cov)
for g in ['mens','womens']:
    s=pd.read_parquet(D+g+'_sched.parquet')
    a=pd.concat([s[[h+'_id',h+'_location',h+'_conference_id']].set_axis(['id','n','c'],axis=1) for h in ['home','away']]).dropna()
    a['id']=a.id.astype(int)
    tm=a.groupby('id').agg(n=('n','first'),c=('c',lambda x:int(x.mode().iat[0])))
    lg_=pd.concat([s[[h+'_id',h+'_logo']].set_axis(['id','l'],axis=1) for h in ['home','away']]).dropna()
    logos={int(i):u for i,u in zip(lg_.id,lg_.l)}
    ids=list(tm.index); ix={t:i for i,t in enumerate(ids)}; N=len(ids)
    confs=sorted(tm.c.unique()); C=len(confs); ci=np.array([confs.index(c) for c in tm.c])
    neutral={int(k):bool(v) for k,v in zip(s.game_id,s.neutral_site)}
    t=pd.read_parquet(D+g+'_team.parquet').drop_duplicates(['game_id','team_id'])
    for c in ['team_id','opponent_team_id','game_id']: t[c]=t[c].astype(int)
    tov=t.total_turnovers.where(t.total_turnovers>0,t.turnovers+t.team_turnovers.fillna(0))
    t['tov']=tov
    t['p1']=t.field_goals_attempted-t.offensive_rebounds+t.tov+0.475*t.free_throws_attempted
    t['poss']=t.groupby('game_id').p1.transform('mean')
    t['loc']=[0 if neutral.get(gm) else (1 if h=='home' else -1) for gm,h in zip(t.game_id,t.team_home_away)]
    t['d1']=t.team_id.isin(ix)&t.opponent_team_id.isin(ix)
    ok=t.d1&t.poss.between(45,110)&(t.groupby('game_id').team_id.transform('size')==2)
    m=t[ok].copy(); m['eff']=100*m.team_score/m.poss
    m['date']=pd.to_datetime(m.game_date.astype(str).str[:10])
    I=m.team_id.map(ix).values; J=m.opponent_team_id.map(ix).values; n=len(m)
    # columns: mu, hfa, off[N], def[N], confO[C], confD[C]
    X=np.zeros((n,2+2*N+2*C)); k=np.arange(n)
    X[:,0]=1; X[:,1]=m['loc']; X[k,2+I]=1; X[k,2+N+J]=-1; X[k,2+2*N+ci[I]]=1; X[k,2+2*N+C+ci[J]]=-1
    y=m.eff.values
    def fit(mask,lt,lc):
        pen=np.r_[0,0.5,np.full(2*N,lt),np.full(2*C,lc)]
        A=X[mask].T@X[mask]+np.diag(pen)
        return np.linalg.solve(A,X[mask].T@y[mask])
    def margins(b,mask):
        d=m[mask][['game_id','poss','team_score','opponent_team_score']].copy(); d['pred']=X[mask]@b*d.poss/100
        g_=d.groupby('game_id'); first=g_.first(); pm=g_.pred.first()-g_.pred.last()
        return pm.values,(first.team_score-first.opponent_team_score).values
    dates=m.date
    cuts=list(pd.date_range('2026-12-01',dates.max()+pd.Timedelta(days=10),freq='10D'))
    folds=list(zip(cuts[:-1],cuts[1:]))
    best=None
    for lt in [3,5,8,12]:
        for lc in [1,3,8,30]:
            P=[];A_=[]
            for lo,hi in folds:
                tr=(dates<lo).values; te=((dates>=lo)&(dates<hi)).values
                p,act=margins(fit(tr,lt,lc),te); P+=list(p);A_+=list(act)
            P=np.array(P);A_=np.array(A_); mae=np.abs(P-A_).mean()
            if best is None or mae<best[0]: best=(mae,lt,lc,(np.sign(P)==np.sign(A_)).mean(),np.sqrt(((P-A_)**2).mean()),len(P))
    mae,lt,lc,acc,sig,ntest=best
    b=fit(np.ones(n,bool),lt,lc)
    mu,hfa=b[0],b[1]
    O=b[2:2+N]+b[2+2*N:2+2*N+C][ci]; Df=b[2+N:2+2*N]+b[2+2*N+C:][ci]
    O-=O.mean(); Df-=Df.mean(); net=O+Df
    pace=m.groupby('team_id').poss.mean().reindex(ids); lgpace=m.poss.mean(); pace=pace.fillna(lgpace).values
    played=m.groupby('team_id').size().reindex(ids).fillna(0).values
    order=[i for i in np.argsort(-net) if played[i]>0]; rank={i:k+1 for k,i in enumerate(order)}
    top25=order[:25]; top50=set(order[:50])
    Phi=lambda z:0.5*(1+math.erf(z/math.sqrt(2)))
    vs25=np.array([np.mean([Phi((net[i]-net[j])*(pace[i]+pace[j])/200/sig) for j in top25 if j!=i]) for i in range(N)])
    mm=m.copy(); mm['opp_net']=[net[j] for j in J]
    sos=mm.groupby('team_id').opp_net.mean().reindex(ids).values
    # four factors, offense & defense
    keys=['field_goals_made','three_point_field_goals_made','field_goals_attempted','three_point_field_goals_attempted','free_throws_attempted','offensive_rebounds','defensive_rebounds','tov','team_score','poss','free_throws_made']
    def agg(df,by): return df.groupby(by)[keys].sum()
    own=agg(m,'team_id'); opp=agg(m,'opponent_team_id')
    def ff(o,d_):
        return [(o.field_goals_made+.5*o.three_point_field_goals_made)/o.field_goals_attempted*100, o.tov/o.poss*100, o.offensive_rebounds/(o.offensive_rebounds+d_.defensive_rebounds)*100, o.free_throws_attempted/o.field_goals_attempted*100, o.three_point_field_goals_attempted/o.field_goals_attempted*100]
    fo=ff(own,opp); fd=ff(opp,own)
    tot=m[keys].sum(); lg=ff(tot,tot)
    # players
    p=pd.read_parquet(D+g+'_player.parquet').drop_duplicates(['game_id','athlete_id'])
    p=p[(p.did_not_play!=True)&(p.minutes>0)&p.athlete_id.notna()].copy()
    for c in ['team_id','opponent_team_id','game_id','athlete_id']: p[c]=p[c].astype(int)
    p=p[p.team_id.isin(ix)]
    gp=t.drop_duplicates('game_id').set_index('game_id').poss
    p['pp']=p.minutes/40*p.game_id.map(gp).where(lambda x:x.between(45,110)).fillna(lgpace)
    p['oppnet']=[net[ix[o]] if o in ix else net.min() for o in p.opponent_team_id]
    p['oppw']=p.oppnet*p.pp
    sc=['minutes','points','field_goals_made','field_goals_attempted','three_point_field_goals_made','three_point_field_goals_attempted','free_throws_made','free_throws_attempted','offensive_rebounds','defensive_rebounds','rebounds','assists','steals','blocks','turnovers','fouls','pp','oppw']
    q=p.groupby(['athlete_id','team_id'])[sc].sum()
    q['gp']=p.groupby(['athlete_id','team_id']).size()
    info=p.groupby(['athlete_id','team_id'])[['athlete_display_name','athlete_position_abbreviation','athlete_jersey']].last()
    q=q.join(info).reset_index()
    V=tot.team_score/tot.poss
    tsa=q.field_goals_attempted+.475*q.free_throws_attempted
    off=q.points-V*tsa+0.2*tsa+0.6*q.assists-V*q.turnovers+0.575*V*q.offensive_rebounds
    de=1.1*V*q.steals+0.575*V*q.blocks+0.225*V*q.defensive_rebounds-0.25*q.fouls
    # creation, shooting gravity and teammate spacing
    mk=pd.read_parquet(D+g+'_pbp.parquet',columns=['is_field_goal','is_made_shot','is_assisted','shooter_player_id','team_id'])
    mk=mk[(mk.is_field_goal==True)&(mk.is_made_shot==True)&(mk.is_assisted!=True)&mk.shooter_player_id.notna()]
    un=mk.groupby([mk.shooter_player_id.astype(int),mk.team_id.astype(int)]).size().to_dict()
    q['unast']=[min(un.get((a_,b_),0),m_) for a_,b_,m_ in zip(q.athlete_id,q.team_id,q.field_goals_made)]
    lg3=q.three_point_field_goals_made.sum()/q.three_point_field_goals_attempted.sum()
    p3=(q.three_point_field_goals_made+50*lg3)/(q.three_point_field_goals_attempted+50)
    space=q.three_point_field_goals_attempted*(p3-(lg3-.04))
    create=q.unast-q.unast.sum()/q.field_goals_made.sum()*q.field_goals_made
    mate=(space.groupby(q.team_id).transform('sum')-space)/(q.pp.groupby(q.team_id).transform('sum')-q.pp).clip(lower=1)
    off=off+0.3*space+0.25*create-0.5*(mate-space.sum()/q.pp.sum())*q.pp
    q['unp']=100*q.unast/q.field_goals_made.where(q.field_goals_made>0)
    q['space']=100*(space/q.pp-space.sum()/q.pp.sum())
    for name,v in [('o',off),('d',de)]:
        avg=v.sum()/q.pp.sum(); q[name]=100*(v/q.pp-avg)
    ti=q.team_id.map(ix)
    sched=(q.oppw/q.pp)/5
    shrink=q.pp/(q.pp+200)
    q['o']=(q.o+sched/2)*shrink; q['d']=(q.d+sched/2+0.2*Df[ti])*shrink
    q['val']=q.o+q.d; q['pts_added']=q.val*q.pp/100
    teamg=t[t.team_id.isin(ix)].groupby('team_id').size()
    q['qual']=(q.minutes>=150)&(q.minutes>=q.team_id.map(teamg)*16)
    q=q.sort_values(['qual','val'],ascending=False).reset_index(drop=True)
    # shots
    sh=pd.read_parquet(D+g+'_pbp.parquet',columns=['game_id','is_field_goal','is_made_shot','shot_value','coordinate_x_raw','coordinate_y_raw','shooter_player_id','offense_team_id','team_id','home_team_id','away_team_id'])
    sh=sh[(sh.is_field_goal==True)&sh.coordinate_x_raw.between(0,50)&sh.coordinate_y_raw.between(-5,94)].copy()
    sh['tid']=sh.team_id.astype(int); sh['made']=sh.is_made_shot.astype(int)
    sh['opp']=np.where(sh.tid==sh.home_team_id.astype(int),sh.away_team_id,sh.home_team_id).astype(int)
    x=sh.coordinate_x_raw; yy=sh.coordinate_y_raw; dist=np.hypot(x-25,yy); three=sh.shot_value==3
    # zones: 0 rim,1 short mid,2 long mid,3 corner 3,4 above-break 3
    sh['z']=np.select([three&(yy<=8),three,dist<=4.5,dist<=12],[3,4,0,1],2)
    # 2ft cells, half court only
    sh['cell']=np.where(yy<=41,((yy+5)//2).astype(int)*25+np.minimum(x//2,24).astype(int),-1)
    def pack(df,key):
        heat={}; zones={}
        # ten chart zones, each stored as attempts,makes: rim, short, long two L/C/R, corner 3 L/R, above-break 3 L/C/R
        ax=(df.coordinate_x_raw-25); yy_=df.coordinate_y_raw
        d_=np.hypot(ax,yy_); mid=np.degrees(np.arctan2(ax.abs(),yy_))<30; left=ax<0
        t3=df.shot_value==3
        h=np.select([t3&(yy_<=8)&left,t3&(yy_<=8),t3&mid,t3&left,t3,d_<=4.5,d_<=12,mid,left],[5,6,8,7,9,0,1,3,2],4)
        for (k_,hh),v_ in df.assign(h=h).groupby([key,'h']).made.agg(['size','sum']).iterrows():
            a=heat.setdefault(int(k_),[0]*20); a[2*int(hh)]=int(v_['size']); a[2*int(hh)+1]=int(v_['sum'])
        z=df.groupby([key,'z']).made.agg(['size','sum'])
        for (k_,zz),a_,mk in zip(z.index,z['size'],z['sum']):
            v=zones.setdefault(int(k_),[0]*10); v[2*int(zz)]=int(a_); v[2*int(zz)+1]=int(mk)
        return heat,zones
    tc,tz=pack(sh,'tid'); dc,dz=pack(sh,'opp')
    ps=sh[sh.shooter_player_id.notna()].copy(); ps['pk']=ps.shooter_player_id.astype(int)*1000000+ps.tid
    pc,pz=pack(ps,'pk')
    lz=sh.groupby('z').made.agg(['size','sum'])
    # game logs
    logs={}
    for row in t[t.team_id.isin(ix)].sort_values('game_date').itertuples():
        o=row.opponent_team_id; oi=ix.get(o)
        logs.setdefault(row.team_id,[]).append([str(row.game_date)[5:10],oi if oi is not None else row.opponent_team_location,row.loc,int(row.team_score),int(row.opponent_team_score),int(row.game_id)])
    ro=pd.read_parquet(D+g+'_rosters.parquet').drop_duplicates(['athlete_id','team_id'])
    txt=lambda v:None if v is None or (isinstance(v,float) and not np.isfinite(v)) or v=='' else str(v)
    bio={(int(x.athlete_id),int(x.team_id)):x for x in ro.itertuples()}
    colors={int(x.team_id):txt(x.team_color) for x in ro.itertuples()}
    hg=s[(s.neutral_site!=True)&s.venue_address_state.notna()&s.home_id.notna()]
    state={int(k_):v_.mode().iat[0] for k_,v_ in hg.groupby('home_id').venue_address_state if len(v_.mode())}
    teams=[]
    for i,tid in enumerate(ids):
        if played[i]==0: continue
        lg_=logs.get(tid,[])
        w=sum(a_[3]>a_[4] for a_ in lg_); l=len(lg_)-w
        v50=[a_ for a_ in lg_ if isinstance(a_[1],int) and a_[1] in top50]
        teams.append(dict(i=i,n=tm.n[tid],c=CONF.get(tm.c[tid],'Other'),rk=rank[i],w=w,l=l,w50=sum(a_[3]>a_[4] for a_ in v50),l50=sum(a_[3]<a_[4] for a_ in v50),
          net=r(net[i]),o=r(mu+O[i]),d=r(mu-Df[i]),pace=r(pace[i]),sos=r(sos[i]),p25=r(100*vs25[i]),
          fo=[r(f_.get(tid,np.nan)) for f_ in fo],fd=[r(f_.get(tid,np.nan)) for f_ in fd],g=lg_,sz=tz.get(tid),sc=tc.get(tid,[]),col=colors.get(tid),st=state.get(tid),logo=logos.get(tid),dz=dz.get(tid),dc=dc.get(tid,[])))
    pl=p.sort_values('game_date'); logmap={}
    for x in pl.itertuples():
        o=ix.get(x.opponent_team_id)
        logmap.setdefault((x.athlete_id,x.team_id),[]).append([str(x.game_date)[5:10],o if o is not None else x.opponent_team_location,neutral.get(x.game_id) and 'n' or ('' if x.home_away=='home' else 'at'),int(x.team_score),int(x.opponent_team_score)]+[int(v) if pd.notna(v) else 0 for v in (x.minutes,x.points,x.rebounds,x.assists,x.steals,x.blocks,x.turnovers,x.field_goals_made,x.field_goals_attempted,x.three_point_field_goals_made,x.three_point_field_goals_attempted,x.free_throws_made,x.free_throws_attempted)]+[int(x.game_id)])
    logs_out=[]; extra=[]
    players=[]
    for row in q.itertuples():
        key=row.athlete_id*1000000+row.team_id; tsa_=row.field_goals_attempted+.475*row.free_throws_attempted
        players.append([row.athlete_display_name,ix[row.team_id],row.athlete_position_abbreviation or '',row.gp,r(row.minutes/row.gp),
          r(row.points/row.gp),r(row.rebounds/row.gp),r(row.assists/row.gp),r(row.steals/row.gp),r(row.blocks/row.gp),r(row.turnovers/row.gp),
          r(50*row.points/tsa_ if tsa_ else np.nan),int(row.field_goals_made),int(row.field_goals_attempted),int(row.three_point_field_goals_made),int(row.three_point_field_goals_attempted),int(row.free_throws_made),int(row.free_throws_attempted),
          r(row.o),r(row.d),r(row.val),r(row.pts_added),int(row.qual),pz.get(key),pc.get(key,[]),r(row.unp),r(row.space),max(0,int(teamg.get(row.team_id,row.gp))-int(row.gp))])
        b_=bio.get((row.athlete_id,row.team_id))
        j=txt(row.athlete_jersey)
        extra.append([txt(b_.height),None if not (b_.weight==b_.weight and b_.weight) else int(float(str(b_.weight).split()[0])),txt(b_.experience_display_value),', '.join(v for v in [txt(b_.birth_place_city),txt(b_.birth_place_state) or txt(b_.birth_place_country)] if v) or None,txt(b_.link_web),txt(b_.jersey) or j] if b_ is not None else [None,None,None,None,None,j])
        logs_out.append(logmap.get((row.athlete_id,row.team_id),[]))
    # box scores with each player's shots, one record per game
    pix={(a_,b_):k for k,(a_,b_) in enumerate(zip(q.athlete_id,q.team_id))}
    bx=pd.read_parquet(D+g+'_player.parquet').drop_duplicates(['game_id','athlete_id'])
    bx=bx[(bx.did_not_play!=True)&(bx.minutes>0)&bx.athlete_id.notna()]
    shx=sh[sh.shooter_player_id.notna()]
    got={}
    for x in zip(shx.game_id,shx.shooter_player_id,shx.coordinate_x_raw,shx.coordinate_y_raw,shx.made,shx.shot_value):
        got.setdefault((int(x[0]),int(x[1])),[]).append(((int(round(x[3]))+5)*51+int(round(x[2])))*4+2*int(x[4])+int(x[5]==3))
    num=lambda v:int(v) if pd.notna(v) else 0
    cols=['minutes','points','rebounds','offensive_rebounds','assists','steals','blocks','turnovers','fouls','field_goals_made','field_goals_attempted','three_point_field_goals_made','three_point_field_goals_attempted','free_throws_made','free_throws_attempted']
    rows={}
    for x in bx.to_dict('records'):
        gm,a_,t_=int(x['game_id']),int(x['athlete_id']),int(x['team_id'])
        rows.setdefault((gm,t_),[]).append([pix.get((a_,t_),-1),x['athlete_display_name'],int(x.get('starter')==True)]+[num(x[c]) for c in cols]+[got.get((gm,a_),[])])
    box={}
    for x in t[t.team_id.isin(ix)|t.opponent_team_id.isin(ix)].to_dict('records'):
        gm,t_=int(x['game_id']),int(x['team_id'])
        b_=box.setdefault(gm,[str(x['game_date'])[:10],int(bool(neutral.get(gm))),[]])
        side=[ix.get(t_,x.get('team_location')),int(x['team_score']),sorted(rows.get((gm,t_),[]),key=lambda z:(-z[2],-z[3]))]
        b_[2].insert(0 if x['team_home_away']=='away' else len(b_[2]),side)
    qq=q[q.qual]
    pavg=[r((qq.minutes/qq.gp).mean()),r((qq.points/qq.gp).mean()),r((qq.rebounds/qq.gp).mean()),r((qq.assists/qq.gp).mean()),r((qq.steals/qq.gp).mean()),r((qq.blocks/qq.gp).mean()),r((qq.turnovers/qq.gp).mean()),r(50*q.points.sum()/(q.field_goals_attempted+.475*q.free_throws_attempted).sum())]
    assert t.game_id.nunique()>=2500 and len(teams)>=340, f'{g}: data looks incomplete, keeping the old site'
    meta=dict(clogo=CONF_LOGOS,mu=r(mu),hfa=r(2*hfa*lgpace/100),sig=r(sig),mae=r(mae),acc=r(100*acc),ntest=ntest,pace=r(lgpace),lg=[r(v) for v in lg],lz=[[int(a_),int(b_)] for a_,b_ in zip(lz['size'],lz['sum'])],pavg=pavg,
      through=str(t.game_date.max())[:10],games=int(t.game_id.nunique()),shots=len(sh),nteams=len(teams),nplayers=len(players))
    js=json.dumps(dict(meta=meta,teams=teams,players=players),separators=(',',':'),default=lambda o:o.item())
    open(f'site/{g}.json','w').write(js)
    open(f'site/{g}-logs.json','w').write(json.dumps(logs_out,separators=(',',':')))
    open(f'site/{g}-box.json','w').write(json.dumps(box,separators=(',',':')))
    build_extras(g,'site',D+g+'_pbp.parquet',D+g+'_player.parquet',s,m,X,fit,lt,lc,ix,q,str(t.game_date.max())[:10])
    open(f'site/{g}-bio.json','w').write(json.dumps(extra,separators=(',',':')))
    print('bio',sum(e[0] is not None for e in extra)/len(extra),sum(e[2] is not None for e in extra)/len(extra))
    print(g,meta,'lambda',lt,lc,len(js)/1e6)
    nm={t_['i']:t_['n'] for t_ in teams}
    for t_ in sorted(teams,key=lambda z:z['rk'])[:15]: print(t_['rk'],t_['n'],t_['w'],t_['l'],t_['net'],t_['sos'],t_['p25'])
    for x_ in [z for z in players if z[22]][:15]: print(x_[0],nm[x_[1]],x_[4],x_[5],x_[6],x_[7],x_[11],x_[20],x_[18],x_[19])
