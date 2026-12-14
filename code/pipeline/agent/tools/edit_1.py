import math
box('plaza_paving', center=(4.5, 14.5, -0.06), size=(19, 23, 0.12), category='floor')

def beam_between(name, a, b, z, height, width, category):
    dx, dy = b[0]-a[0], b[1]-a[1]
    box(name, center=((a[0]+b[0])/2, (a[1]+b[1])/2, z), size=(math.hypot(dx,dy), width, height), yaw=math.atan2(dy,dx), category=category)

def fence_run(name, a, b):
    dx, dy = b[0]-a[0], b[1]-a[1]
    length = math.hypot(dx,dy)
    beam_between(name+'_curb', a, b, 0.09, 0.18, 0.24, 'curb')
    for j,z in enumerate((0.30,0.83,1.02)):
        beam_between(name+'_rail_'+str(j+1), a,b,z,0.035,0.035,'fence')
    count = int(length/0.28)
    for i in range(count+1):
        t=i/count
        x,y=a[0]+dx*t,a[1]+dy*t
        box(name+'_picket_%02d'%i, center=(x,y,0.64), size=(0.025,0.025,0.88), category='fence')
    posts=max(1,int(length/2.2))
    for i in range(posts+1):
        t=i/posts
        x,y=a[0]+dx*t,a[1]+dy*t
        box(name+'_post_%02d'%i,center=(x,y,0.62),size=(0.07,0.07,1.08),category='fence')

fence_run('west_fence',(-2.6,22.3),(7.55,14.75))
fence_run('east_fence',(7.55,14.75),(12.4,24.3))

box('rear_building_wall',center=(3.7,26.55,1.62),size=(13.8,0.35,3.24),category='wall')
box('rear_building_right_return',center=(10.55,27.75,1.62),size=(0.3,2.7,3.24),category='wall')
box('rear_building_roof',center=(3.7,27.7,3.29),size=(14.1,2.6,0.16),category='ceiling')
for i,x in enumerate((-1.7,0.4,2.5,4.6,6.7,8.8)):
    box('rear_window_%02d'%i,center=(x,26.35,1.85),size=(1.25,0.035,1.15),category='window')

for i,(x,y,h) in enumerate(((-1.15,21.4,3.15),(3.05,19.65,3.18),(8.6,22.45,3.12))):
    cylinder('streetlight_%d_pole'%i,center=(x,y,h/2),radius=0.045,height=h,category='streetlight')
    box('streetlight_%d_head'%i,center=(x,y,h+0.06),size=(0.42,0.34,0.22),category='streetlight')
    cylinder('streetlight_%d_base'%i,center=(x,y,0.12),radius=0.12,height=0.24,category='streetlight')

for i,(x,y,s) in enumerate(((-1.4,23.0,2.5),(0.9,22.3,2.7),(3.1,21.1,2.5),(5.4,21.2,2.8),(8.8,20.2,3.0),(10.9,23.1,2.6))):
    cylinder('tree_%d_trunk'%i,center=(x,y,1.25),radius=0.10,height=2.5,category='tree')
    ellipsoid('tree_%d_crown'%i,center=(x,y,3.25),size=(s,s,1.7),category='tree')
