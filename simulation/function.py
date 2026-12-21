import numpy as np
from numpy.random import RandomState

from common.utils.rnn_func import  mw_to_dbm
from configs.fading_schema import RiceConfig,LosConfig,NLosConfig


# 反射波のフェージング応答(1波形分)を返す
def make_nlos_fading(nlos_cfg:NLosConfig , rnd: RandomState):
    lm = nlos_cfg.l-1 # L-直接波の数=L-1
    theta = rnd.rand(lm) * 2 * np.pi
    phi = rnd.rand(lm) * 2 * np.pi

    h = []
    x = 0.0
    for _ in range(nlos_cfg.data_num):
        x += nlos_cfg.delta_d
        r_i = 1.0  # (多分)1で固定で良い たぶん
        h_i = np.sum(
            r_i
            * np.exp(1j * (theta + (2 * np.pi / nlos_cfg.lambda_0) * x * np.cos(phi)))
        )
        h_i /= np.sqrt(lm)
        h.append(h_i)

    return np.array(h)
    
# 直接波のフェージング応答(1波形分)を返す
def make_los_fading(los_cfg:LosConfig):
    # theta0 = np.random.rand() * 2 * np.pi
    theta0 = 0  # 多分これでいい 多分
    h = []
    x = 0.0
    for _ in range(los_cfg.data_num):
        x += los_cfg.delta_d
        h_i = los_cfg.r0 * np.exp(1j * ((2 * np.pi / los_cfg.lambda_0) * x + theta0))
        
        h.append(h_i)

    return np.array(h)

def make_rice_fading(rice_cfg: RiceConfig, rnd: RandomState):
    h_nlos = make_nlos_fading(rice_cfg, rnd)
    h_los = make_los_fading(rice_cfg)

    return h_nlos + h_los


def make_shadowing(simu_cfg, rnd):
    data_num=simu_cfg.data_num
    sigma_shadow=simu_cfg.sigma_shadow
    d_c=simu_cfg.d_c

    pacf=list(getattr(simu_cfg,"shadowing_pacf",[]))  # schema.py に無い場合は [] (=1次AR)
    if len(pacf)>2:
        raise ValueError("3次ARモデルなので shadowing_pacf は [κ2, κ3] の2個までにしてください")
    k2,k3=(pacf+[0.0,0.0])[:2]

    rho=0.5**(simu_cfg.delta_d/d_c)  # ラグ1相関 (元の式の a)
    if max(abs(rho),abs(k2),abs(k3))>=1:
        raise ValueError("κ2, κ3 は -1 < κ < 1 にしてください")

    # 1次 (2点目用)
    g1=np.sqrt(1-rho**2)
    # 2次 (3点目用)
    b1,b2=rho*(1-k2),k2
    g2=g1*np.sqrt(1-k2**2)
    # 3次 (本体)
    a1=b1-k3*b2
    a2=b2-k3*b1
    a3=k3
    g3=g2*np.sqrt(1-k3**2)

    s=np.zeros(data_num)
    w=rnd.standard_normal(data_num)  # N(0,1)

    s[0]=w[0]  # 元の式と同じく1点目は N(0,1) (shadow[0]=b[0] に対応)
    if data_num>1:
        s[1]=rho*s[0]+g1*w[1]                 # 過去1点しかないので1次の式
    if data_num>2:
        s[2]=b1*s[1]+b2*s[0]+g2*w[2]          # 過去2点しかないので2次の式
    for n in range(3,data_num):
        s[n]=a1*s[n-1]+a2*s[n-2]+a3*s[n-3]+g3*w[n]

    shadow=sigma_shadow*s  # [dB]
    return shadow

 #マルチパスとシャドウイングの統合
def make_rice_shadowing(simu_cfg, rnd):
    fading = make_rice_fading(simu_cfg, rnd)
    power = np.abs(fading)**2
    power_db = mw_to_dbm(power)
    shadow = make_shadowing(simu_cfg, rnd)
    receive_power = power_db + shadow
    return receive_power





    




def make_path_loss(simu_cfg,rnd):
    fc = simu_cfg.f / 1e9      
    c = simu_cfg.c

    h_bs = 25.0                # BS基地局の高さ[m]
    h_ut = 1.5                 # UE受信局の高さ[m]

    data_num = simu_cfg.data_num

    r = 900*np.sqrt(rnd.rand())
    theta = rnd.uniform(0,2*np.pi)

    x1 = r*np.cos(theta)
    y1 = r*np.sin(theta)

    angle = rnd.uniform(0,2*np.pi)
    dist = dist = (data_num - 1) * simu_cfg.delta_d
    for n in range(data_num):
        distance_from_start = np.linspace(0,dist,data_num)  #この計算だとBSとUTが10mより近くなる可能性があるのでのちに修正

    x = (x1+distance_from_start * np.cos(angle))
    y = (y1+distance_from_start * np.sin(angle))

    # 2次元距離
    d2d = np.sqrt(x**2+y**2)

    # 3次元距離
    d3d = np.sqrt(d2d**2 + (h_bs-h_ut)**2)

    # ブレークポイント
    d_bp = 4 * (h_bs - 1) * (h_ut - 1) * fc * 1e9 / c

    # LOS
    pl_los = np.zeros_like(d3d)
    a = d2d <= d_bp
    pl_los[a] = (
        28+22*np.log10(d3d[a])+20*np.log10(fc)
    )
    a = d2d > d_bp
    pl_los[a] = (
        28+40*np.log10(d3d[a])+20*np.log10(fc)-9*np.log10(d_bp**2+(h_bs-h_ut)**2)
    )

    # NLOS
    pl_nlos = (
        13.54+39.08*np.log10(d3d)+20*np.log10(fc)-0.6*(h_ut-1.5)
    )
    pl_nlos = np.maximum(pl_los, pl_nlos)

    # LOS確率
    p_los = np.zeros_like(d2d)

    a = d2d <= 18
    p_los[a] = 1.0

    a = d2d > 18
    p_los[a] = (
        18/d2d[a]+ np.exp(-d2d[a]/63)* (1-18/d2d[a])
    )


    if rnd.rand() < np.mean(p_los):
        path_loss = pl_los
    else:
        path_loss = pl_nlos


    return path_loss


def make_pathloss(simu_cfg, rnd):
    path_loss=make_path_loss(simu_cfg,rnd)
    receive_power=-path_loss
    
    return receive_power


#マルチパス＋パスロス
def make_rice_pathloss(simu_cfg, rnd):
    fading=make_rice_fading(simu_cfg, rnd)
    power_db = mw_to_dbm(np.abs(fading) ** 2)
    path_loss=make_path_loss(simu_cfg,rnd)
    receive_power=power_db-path_loss
    
    return receive_power



#シャドウイング＋パスロス
def make_shadow_pathloss(simu_cfg, rnd):
    shadow=make_shadowing(simu_cfg,rnd)
    path_loss=make_path_loss(simu_cfg,rnd)
    receive_power=shadow-path_loss
    
    return receive_power



#マルチパス＋シャドウイング＋パスロス
def make_rice_shadow_pathloss(simu_cfg, rnd):
    fading = make_rice_fading(simu_cfg, rnd)
    power_db = mw_to_dbm(np.abs(fading) ** 2)
    shadow = make_shadowing(simu_cfg, rnd)
    path_loss = make_path_loss(simu_cfg,rnd)
    receive_power = power_db + shadow - path_loss

    return receive_power
