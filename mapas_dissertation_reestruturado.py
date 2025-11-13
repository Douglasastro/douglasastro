#!/usr/bin/env python
# -*- coding: utf-8 -*-

# from ReddeningCorrections import deredden
# from ifscube.io import line_fit
# from ReddeningCorrections import ccm
import matplotlib as mpl
from matplotlib import pyplot as plt
from astropy.io import fits
from scipy import ndimage
import numpy as np
from photutils.isophote import EllipseGeometry, Ellipse
from photutils.isophote import build_ellipse_model
from photutils import EllipticalAperture
from photutils import CircularAperture
from photutils import aperture_photometry
import pyneb as pn
from matplotlib import cm
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
# import seaborn as sns
# df = sns.load_dataset('iris')
from scipy.stats import kde
from scipy.stats.stats import pearsonr as rp
import copy
from matplotlib.patches import Circle

# --- util: log10 de razão com máscara segura ---
def safe_log_ratio(num, den):
    import numpy as np
    with np.errstate(divide='ignore', invalid='ignore'):
        valid = np.isfinite(num) & np.isfinite(den) & (num > 0) & (den > 0)
        out = np.full_like(num, np.nan, dtype=float)
        out[valid] = np.log10(num[valid] / den[valid])
    return out


# Algumas definicoes
cs=300000.
sl=0.1
sm=0.5

Hb_4861=0
OIII_4959=1
OIII_5007=2
HeI_5876 = 3
OI_6300 = 4
NII_6548=5
Ha_6563=6
NII_6583=7
SII_6716=8
SII_6731=9


Hb_4861b=10
OIII_4959b=11
OIII_5007b=12
NII_6548b=13
Ha_6563b=14
NII_6583b=15
SII_6716b=16
SII_6731b=17


#ler as linhas de emissão
X = fits.open('fIRAS06487_MEF_2g3_rot180.fits') #
'''Filename: IRAS06487+2208_1gh.fits - .info()
No.     Name      Ver   Type      Cards   Dimensions    Format
  0  PRIMARY       1 PrimaryHDU      67   ()
  1  RESTWAVE      1 ImageHDU        12   (1967,)    float64
  2  FITSPEC       1 ImageHDU        15   (59, 90, 1967)    float32
  3  VAR           1 ImageHDU        15   (59, 90, 1967)    float32
  4  FITCONT       1 ImageHDU        15   (59, 90, 1967)    float32
  5  STELLAR       1 ImageHDU        15   (59, 90, 1967)    float32
  6  MODEL         1 ImageHDU        15   (59, 90, 1967)    float32
  7  SOLUTION      1 ImageHDU        16   (59, 90, 45)    float64
  8  RED_CHI       1 ImageHDU        15   (59, 90)    float64
  9  INIGUESS      1 ImageHDU        14   (45,)    float64
 10  FLUX_M        1 ImageHDU        16   (59, 90, 9)    float64
 11  FLUX_D        1 ImageHDU        16   (59, 90, 9)    float64
 12  EQW_M         1 ImageHDU        16   (59, 90, 9)    float64
 13  EQW_D         1 ImageHDU        16   (59, 90, 9)    float64
 14  STATUS        1 ImageHDU        15   (59, 90)    float64
 15  MASK2D       1 ImageHDU        15   (59, 90)    int64
 16  SPECIDX       1 BinTableHDU     15   5310R x 2C    [K, K]
 17  PARNAMES      1 BinTableHDU     15   45R x 2C    [9A, 9A]
 18  FEATWL        1 BinTableHDU     15   9R x 2C    [9A, D]
 19  FITCONFIG     1 BinTableHDU     13   88R x 2C    [64A, 64A]
'''

cube=np.array(X['FITSPEC'].data)
model=np.array(X['MODEL'].data)
stellar=np.array(X['STELLAR'].data)
wave=np.array(X['RESTWAVE'].data)

crval3=X[1].header['crval3']
cd3_3=X[1].header['cd3_3']
crpix3=X[1].header['crpix3']
lam=np.arange(0,len(cube[:,0,0]),1)
lam=(lam)*cd3_3 + crval3
px1=int((6050-crval3)/cd3_3)
px2=int((6150-crval3)/cd3_3)
cnt=np.nanmedian(X['fitspec'].data[px1:px2,:,:],axis=0)#


def ampf(n):
  return X['SOLUTION'].data[3*n]
#
def velf(n):
  return X['SOLUTION'].data[3*n+1]

def sigf(n):
  return X['SOLUTION'].data[3*n+2]

#def Gauss_component(lamb,n,c,lambREST):
#    v = velf(n)[:,38,19]
#    lambO = (1 + v/cs) * lambREST
#    a = ampf(n)[:,38,19]
#sigma = sigf(n)[:,38,19]
#return a * np.exp(- 0.5((lamb - lamb0) / sigma)**2) + c

#def flux(n):
#    return X['FLUX_M'].data[n]

#plt.plot(wave[2437:2591],cube[2437:2591,38,19])
#plt.show()


flux=X['FLUX_M'].data
amp=flux*0
vel=flux*0
sig=flux*0
eqw=X['EQW_M'].data * (-1)

for i in range(0,len(flux[:,0,0])):
  amp[i,:,:]=ampf(i)
  vel[i,:,:]=velf(i)
  sig[i,:,:]=sigf(i)



# calular os desvios padrao no azul e no vermelho
residuals=np.array(X['FITSPEC'].data)-np.array(X['MODEL'].data)
stdb=np.nanstd(residuals[800:900,:,:],axis=0)# compute the standard deviation to mask bad flux values
#stdb= ndimage.filters.gaussian_filter(stdb,0.5)
stdr=np.nanstd(residuals[2350:2450,:,:],axis=0)# compute the standard deviation to mask bad flux values

# --- função util para filtrar por amplitude (AMP) < limiar local (thr) e ajustar velocidades pelo sistêmico ---
def filt(idx, thr):
    f, v, s, a = flux[idx], vel[idx] - systemic, sig[idx], amp[idx]
    m = a < thr
    f[m] = np.nan
    v[m] = np.nan
    s[m] = np.nan
    return f, v, s, a

#stdr= ndimage.filters.gaussian_filter(stdr,0.5)
#stdb=stdr


# encontrar o pico do continuo
# encontrando o pico do continuum
xcen = []
ycen = []
'''for i in range(len(cnt[0,:])):
    for j in range(len(cnt[:,0])):
        maior = np.amax(cnt)
        if cnt[j,i]==maior:
            xc = i
            yc = j'''

arr2D= cnt
arr2D=arr2D/np.mean(arr2D) # para trabalhar com numeros menores, o ideal seria ser magnitudes
result = np.where(arr2D == np.amax(arr2D))

pa=10
sma=20
eps=0.7
isolist=np.array([])
while ((np.size(isolist) == 0) & (pa <=360)) :
  geometry = EllipseGeometry(x0=result[1][0], y0=result[0][0], sma=sma, eps=eps,pa=pa*np.pi/180.)
  ellipse = Ellipse(arr2D, geometry)
  isolist = ellipse.fit_image()
#print('finding best solution for elipse using PA='+str(pa))
  pa=pa+1

yc=isolist.y0[0]
xc=isolist.x0[0]
print(xc,yc)
# --- extent centrado no (xc,yc) para os mapas BPT (eixo X invertido) ---
h_bpt, w_bpt = cnt.shape
ext_bpt = ((w_bpt-1 - xc)*sl, -xc*sl, -yc*sl, (h_bpt-1 - yc)*sl)
# A origem do gráfico (0,0) será centralizada nos pixels (10, 35)
x_pix_rot = 10
y_pix_rot = 35
nx = cnt.shape[1]
ny = cnt.shape[0]
ext = [
    (0 - x_pix_rot) * sl,
    (nx - x_pix_rot) * sl,
    (0 - y_pix_rot) * sl,
    (ny - y_pix_rot) * sl,
]


# --- Helpers para contorno usando o mesmo sistema do imshow ---
def _mesh_from_extent(ext, shape):
  ny_, nx_ = shape
  x = np.linspace(ext[0], ext[1], nx_)
  y = np.linspace(ext[2], ext[3], ny_)
  return np.meshgrid(x, y)

def add_contours(ax, Z, *, levels=None, vmin=None, vmax=None, nlevels=8, **kwargs):
  """
  Desenha contornos alinhados ao 'extent' do imshow.
  Use EITHER 'levels' OU ('vmin','vmax' + 'nlevels').
  """
  if Z is None or Z.size == 0:
    return
  Xg, Yg = _mesh_from_extent(ext, Z.shape)
  if levels is None:
    if vmin is None or vmax is None:
      finite = np.isfinite(Z)
      if not np.any(finite):
        return
      vmin = np.nanmin(Z)
      vmax = np.nanmax(Z)
    levels = np.linspace(vmin, vmax, nlevels)
  # Evita warnings se tudo é NaN
  if not np.any(np.isfinite(Z)):
    return
  if 'colors' not in kwargs:
      kwargs['colors'] = 'gainsboro'


  ax.contour(Xg, Yg, Z, levels=levels, linestyles='solid', **kwargs)





def add_contours_like_imshow(ax, data, *, use_log=False, nlevels=7, color='gainsboro'):
    """
    Desenha contornos alinhados ao imshow do painel atual.
    - data: matriz original (antes de flipar)
    - use_log: se True, usa log10(data) para níveis e contornos
    - nlevels: número de níveis
    - color: cor dos contornos (padrão: 'gainsboro')
    """
    if data is None:
        return
    import numpy as _np
    Z = _np.array(data, dtype=float)
    if use_log:
        with _np.errstate(divide='ignore', invalid='ignore'):
            Z = _np.log10(Z)
    # Aplicar os mesmos flips do imshow
    Zp = _np.flipud(_np.fliplr(Z))
    # Determinar limites ignorando NaNs e infs
    finite = _np.isfinite(Zp)
    if not _np.any(finite):
        return
    vmin = _np.nanpercentile(Zp, 2)
    vmax = _np.nanpercentile(Zp, 98)
    add_contours(ax, Zp, vmin=vmin, vmax=vmax, nlevels=nlevels, colors=color)

# calcular a distancia a partir do nucleo
rad=flux[0,:,:]*0.0
nx=len(rad[0,:])
ny=len(rad[:,0])
for i in range(0,nx):
  for j in range(0,ny):
    rad[j,i]=((j-yc)**2+(i-xc)**2)**0.5*sl




vh=vel[OIII_5007,:,:]
systemic = np.nanmean(vh[rad < 0.3])

#------------------------------------------------------
stdb=3*stdb
stdr=3*stdr

#Hbeta
f_hb_n, v_hb_n, s_hb_n, a_hb_n, ew_hb_n = flux[Hb_4861,:,:], vel[Hb_4861,:,:]-systemic, sig[Hb_4861,:,:], amp[Hb_4861,:,:], eqw[Hb_4861,:,:]
f_hb_n[a_hb_n < stdb], v_hb_n[a_hb_n < stdb], s_hb_n[a_hb_n < stdb]  = np.nan, np.nan, np.nan

f_hb_b, v_hb_b, s_hb_b, a_hb_b, ew_hb_b = flux[Hb_4861b,:,:], vel[Hb_4861b,:,:]-systemic, sig[Hb_4861b,:,:], amp[Hb_4861b,:,:], eqw[Hb_4861b,:,:]
f_hb_b[a_hb_b < stdr], v_hb_b[a_hb_b < stdr], s_hb_b[a_hb_b < stdr]  = np.nan, np.nan, np.nan


#[OIII]5007
f_oiii_n, v_oiii_n, s_oiii_n, a_oiii_n = flux[OIII_5007,:,:],vel[OIII_5007,:,:]-systemic,sig[OIII_5007,:,:],amp[OIII_5007,:,:]
f_oiii_n[a_oiii_n < stdb], v_oiii_n[a_oiii_n < stdb], s_oiii_n[a_oiii_n < stdb] = np.nan, np.nan, np.nan

f_oiii_b , v_oiii_b, s_oiii_b, a_oiii_b = flux[OIII_5007b,:,:], vel[OIII_5007b,:,:]-systemic, sig[OIII_5007b,:,:], amp[OIII_5007b,:,:]
f_oiii_b[a_oiii_b < stdb], v_oiii_b[a_oiii_b < stdb], s_oiii_b[a_oiii_b < stdb] = np.nan, np.nan, np.nan


#[OIII]4959
f_oiii_n59, v_oiii_n59, s_oiii_n59, a_oiii_n59 = flux[OIII_4959,:,:],vel[OIII_4959,:,:]-systemic,sig[OIII_4959,:,:],amp[OIII_4959,:,:]
f_oiii_n59[a_oiii_n59 < stdb], v_oiii_n59[a_oiii_n59 < stdb], s_oiii_n59[a_oiii_n59 < stdb] = np.nan, np.nan, np.nan

f_oiii_b59 , v_oiii_b59, s_oiii_b59, a_oiii_b59 = flux[OIII_4959b,:,:], vel[OIII_4959b,:,:]-systemic, sig[OIII_4959b,:,:], amp[OIII_4959b,:,:]
f_oiii_b59[a_oiii_b59 < stdb], v_oiii_b59[a_oiii_b59 < stdb], s_oiii_b59[a_oiii_b59 < stdb] = np.nan, np.nan, np.nan


#HeI_5876
f_he, v_he, s_he, a_he = flux[HeI_5876,:,:],vel[HeI_5876,:,:]-systemic, sig[HeI_5876,:,:], amp[HeI_5876,:,:]
f_he[a_he < stdb],v_he[a_he < stdb],s_he[a_he < stdb]  = np.nan, np.nan, np.nan


#[OI]6300
f_oi, v_oi, s_oi, a_oi = flux[OI_6300,:,:],vel[OI_6300,:,:]-systemic,sig[OI_6300,:,:],amp[OI_6300,:,:]
f_oi[a_oi < stdr], v_oi[a_oi < stdr], s_oi[a_oi < stdr] = np.nan, np.nan, np.nan


#Halpha
f_ha_n, v_ha_n, s_ha_n, a_ha_n, ew_ha_n = flux[Ha_6563,:,:], vel[Ha_6563,:,:]-systemic, sig[Ha_6563,:,:], amp[Ha_6563,:,:], eqw[Ha_6563,:,:]
f_ha_n[a_ha_n < stdr], v_ha_n[a_ha_n < stdr], s_ha_n[a_ha_n < stdr]  = np.nan, np.nan, np.nan

f_ha_b, v_ha_b, s_ha_b, a_ha_b, ew_ha_b = flux[Ha_6563b,:,:], vel[Ha_6563b,:,:]-systemic, sig[Ha_6563b,:,:], amp[Ha_6563b,:,:], eqw[Ha_6563b,:,:]
f_ha_b[a_ha_b < stdr], v_ha_b[a_ha_b < stdr], s_ha_b[a_ha_b < stdr]  = np.nan, np.nan, np.nan

# NII_6548
f_nii_n, v_nii_n, s_nii_n, a_nii_n = flux[NII_6548,:,:], vel[NII_6548,:,:]-systemic, sig[NII_6548,:,:], amp[NII_6548,:,:]
f_nii_n[a_nii_n  < stdr], v_nii_n[a_nii_n  < stdr], s_nii_n[a_nii_n  < stdr]  = np.nan, np.nan, np.nan


f_nii_b, v_nii_b, s_nii_b, a_nii_b = flux[NII_6548b,:,:], vel[NII_6548b,:,:]-systemic, sig[NII_6548b,:,:], amp[NII_6548b,:,:]
f_nii_b[a_nii_b  < stdr], v_nii_b[a_nii_b < stdr], s_nii_b[a_nii_b  < stdr]  = np.nan, np.nan, np.nan


# NII_6583
f_nii_n83, v_nii_n83, s_nii_n83, a_nii_n83 = flux[NII_6583,:,:], vel[NII_6583,:,:]-systemic, sig[NII_6583,:,:], amp[NII_6583,:,:]
f_nii_n83[a_nii_n83  < stdr], v_nii_n83[a_nii_n83  < stdr], s_nii_n83[a_nii_n83  < stdr]  = np.nan, np.nan, np.nan


f_nii_b83, v_nii_b83, s_nii_b83, a_nii_b83 = flux[NII_6583b,:,:], vel[NII_6583b,:,:]-systemic, sig[NII_6583b,:,:], amp[NII_6583b,:,:]
f_nii_b83[a_nii_b83  < stdr], v_nii_b83[a_nii_b83 < stdr], s_nii_b83[a_nii_b83  < stdr]  = np.nan, np.nan, np.nan


#[SII]6716

f_sii_n, v_sii_n, s_sii_n, a_sii_n = flux[SII_6716,:,:], vel[SII_6716,:,:]-systemic, sig[SII_6716,:,:], amp[SII_6716,:,:]
f_sii_n[a_sii_n  < stdr], v_sii_n[a_sii_n  < stdr], s_sii_n[a_sii_n  < stdr]  = np.nan, np.nan, np.nan


f_sii_b, v_sii_b, s_sii_b, a_sii_b = flux[SII_6716b,:,:], vel[SII_6716b,:,:]-systemic, sig[SII_6716b,:,:], amp[SII_6716b,:,:]
f_sii_b[a_sii_b  < stdr], v_sii_b[a_sii_b < stdr], s_sii_b[a_sii_b  < stdr]  = np.nan, np.nan, np.nan


#[SII]6731

f_sii_n31, v_sii_n31, s_sii_n31, a_sii_n31 = flux[SII_6731,:,:], vel[SII_6731,:,:]-systemic, sig[SII_6731,:,:], amp[SII_6731,:,:]
f_sii_n31[a_sii_n31  < stdr], v_sii_n31[a_sii_n31  < stdr], s_sii_n31[a_sii_n31  < stdr]  = np.nan, np.nan, np.nan

f_sii_b31, v_sii_b31, s_sii_b31, a_sii_b31 = flux[SII_6731b,:,:], vel[SII_6731b,:,:]-systemic, sig[SII_6731b,:,:], amp[SII_6731b,:,:]
f_sii_b31[a_sii_b31  < stdr], v_sii_b31[a_sii_b31 < stdr], s_sii_b31[a_sii_b31  < stdr]  = np.nan, np.nan, np.nan


# definicoes das figuras:
font = {'size': 10, 'family':'serif'} # 11
mpl.rc('font', **font)      # converte todas as fontes do grafico no estilo 'font'
cmap1 = copy.copy(mpl.colormaps.get_cmap("gist_heat")) #plt.cm.gist_heat
cmap1.set_bad(color='white')
cmap2 =  copy.copy(mpl.colormaps.get_cmap("jet")) #plt.cm.jet
cmap2.set_bad(color='white')
cmap3 = copy.copy(mpl.colormaps.get_cmap("inferno")) #plt.cm.inferno
cmap3.set_bad(color='white')
ext = [x_pix_rot*sl, (nx - x_pix_rot)*sl*(-1), y_pix_rot*sl*(-1), (ny - y_pix_rot)*sl]

# Placeholder for xticks_vals, as it's not defined in the original script
xticks_vals = [-2, -1, 0, 1]

### Figura inicia aqui (fluxo, velocidade, sigma, h3 e h4)
################################################
#definiçoes de limites das barras de cores
vi,vf=-250,250
si,sf=20,250
vib,vfb=-250,250
sib,sfb=20,300
cv = np.linspace(vi, vf, num=5)
cs = np.linspace(si, sf, num=5)
vrni, vrnf = -0.9, -0.1
crni = np.linspace(vrni, vrnf, num=5)
vrnio, vrnfo = -1.4, -0.3
crnio = np.linspace(vrnio, vrnfo, num=5)


#fig=plt.figure(figsize=(16, 12))  # 15, 5 para 3 paineis
#fig.subplots_adjust(left=0.15, wspace=0.1)

##------------------------------------------------------Maps_flux----------------------------------------------------------------------------------
# --- Maps_flux_n --- 




#--------------------------------------------------------------------------BPT DIAGRAMS

# narrow
f_hb_n ,_,_,a_hb_n  = filt(Hb_4861 , stdb)
f_oiii_n,_,_,a_oiii = filt(OIII_5007, stdb)
f_ha_n ,_,_,a_ha_n  = filt(Ha_6563 , stdr)
f_nii_n ,_,_,a_nii  = filt(NII_6583, stdr)
f_oi    ,_,_,a_oi   = filt(OI_6300 , stdr)
f_sii_n ,_,_,a_sii  = filt(SII_6716, stdr)
f_sii_n31,_,_,_     = filt(SII_6731, stdr)

# broad
f_hb_b ,_,_,a_hb_b  = filt(Hb_4861b , stdr)
f_oiii_b,_,_,a_o3b  = filt(OIII_5007b, stdb)
f_ha_b ,_,_,a_ha_b  = filt(Ha_6563b , stdr)
f_nii_b ,_,_,a_niib = filt(NII_6583b, stdr)
f_sii_b ,_,_,a_siib = filt(SII_6716b, stdr)
f_sii_b31,_,_,_     = filt(SII_6731b, stdr)

# ----------------- RAZÕES ------------------
# narrow
o3hb_n = np.log10(f_oiii_n/f_hb_n)
niiha_n= np.log10(f_nii_n /f_ha_n)
oiha_n = np.log10(f_oi    /f_ha_n)
siiha_n= np.log10((f_sii_n+f_sii_n31)/f_ha_n)

# broad
o3hb_b = np.log10(f_oiii_b/f_hb_b)
niiha_b= np.log10(f_nii_b /f_ha_b)
siiha_b= np.log10((f_sii_b+f_sii_b31)/f_ha_b)

# --------- CURVAS BPT ---------
x0 = np.arange(135)*0.01-1.49
ka = 0.61/(x0-0.05)+1.3   # Kauffmann+03
x1 = np.arange(200)*0.01-1.49
kw = 0.61/(x1-0.47)+1.19  # Kewley+01
x2 = np.arange(200)*0.01-0.1999
y2 = 1.01*x2 + 0.48       # Cid Fernandes+10

# OI
x22 = np.linspace(-2, -0.7); x33 = np.linspace(-1.12, 1)
agn = 0.73/(x22 + 0.59) + 1.33
ls  = 1.18*x33 + 1.30
# SII
x00 = np.linspace(-1, 0.2); x11 = np.linspace(-0.315, 1.5)
sf  = 0.72/(x00 - 0.32) + 1.30
sy  = 1.89*x11 + 0.76

# --------- MÁSCARAS (SF/TO/LINER/Seyfert) ---------
def masks_nii(o3hb, niiha):
    m = np.empty_like(o3hb)*np.nan
    sey_o3 = np.where( (o3hb >= (0.61/(niiha-0.47)+1.19)) & (o3hb >= (1.01*niiha+0.48)), o3hb, np.nan)
    sey_ni = np.where(~np.isnan(sey_o3), niiha, np.nan); m[~np.isnan(sey_o3)] = 3
    lin_o3 = np.where( (o3hb >= (0.61/(niiha-0.47)+1.19)) & (o3hb <= (1.01*niiha+0.48)), o3hb, np.nan)
    lin_ni = np.where(~np.isnan(lin_o3), niiha, np.nan); m[~np.isnan(lin_o3)] = 2
    to_o3  = np.where( (o3hb <  (0.61/(niiha-0.47)+1.19)) & (o3hb >= (0.61/(niiha-0.05)+1.3)), o3hb, np.nan)
    to_ni  = np.where(~np.isnan(to_o3),  niiha, np.nan);   m[~np.isnan(to_o3)]  = 1
    sf_o3  = np.where(  o3hb <= (0.61/(niiha-0.05)+1.3), o3hb, np.nan)
    sf_ni  = np.where(~np.isnan(sf_o3),  niiha, np.nan);   m[~np.isnan(sf_o3)]  = 0
    return (sey_ni, sey_o3, lin_ni, lin_o3, to_ni, to_o3, sf_ni, sf_o3, m)

def masks_sii(o3hb, siiha):
    m = np.empty_like(o3hb)*np.nan
    sey_o3 = np.where( (o3hb >= (0.72/(siiha-0.32)+1.30)) & (o3hb >= (1.89*siiha+0.76)), o3hb, np.nan)
    sey_si = np.where(~np.isnan(sey_o3), siiha, np.nan); m[~np.isnan(sey_o3)] = 3
    lin_o3 = np.where( ((siiha<0.3) & (o3hb >= (0.72/(siiha-0.32)+1.30)) & (o3hb < (1.89*siiha+0.76))) |
                       ((siiha>=0.3) & (o3hb <= (0.72/(siiha-0.32)+1.30)) & (o3hb < (1.89*siiha+0.76))), o3hb, np.nan)
    lin_si = np.where(~np.isnan(lin_o3), siiha, np.nan); m[~np.isnan(lin_o3)] = 2
    sf_o3  = np.where( (siiha<0.3) & (o3hb < (0.72/(siiha-0.32)+1.30)), o3hb, np.nan)
    sf_si  = np.where(~np.isnan(sf_o3),  siiha, np.nan); m[~np.isnan(sf_o3)]  = 1
    return (sey_si, sey_o3, lin_si, lin_o3, sf_si, sf_o3, m)

def masks_oi(o3hb, oiha):
    m = np.empty_like(o3hb)*np.nan
    sey_o3 = np.where( (o3hb >= (0.73/(oiha+0.59)+1.33)) & (o3hb > (1.18*oiha+1.30)), o3hb, np.nan)
    sey_oi = np.where(~np.isnan(sey_o3), oiha, np.nan); m[~np.isnan(sey_o3)] = 3
    lin_o3 = np.where( (oiha<=-0.59) & (o3hb >= (0.73/(oiha+0.59)+1.33)) & (o3hb <= (1.18*oiha+1.30)), o3hb, np.nan)
    lin_oi = np.where(~np.isnan(lin_o3), oiha, np.nan); m[~np.isnan(lin_o3)] = 2
    sf_o3  = np.where( (oiha<-0.8) & (o3hb < (0.73/(oiha+0.59)+1.33)), o3hb, np.nan)
    sf_oi  = np.where(~np.isnan(sf_o3),  oiha, np.nan); m[~np.isnan(sf_o3)]  = 1
    return (sey_oi, sey_o3, lin_oi, lin_o3, sf_oi, sf_o3, m)

# --------- NARROW ---------
sey_ni, sey_o3, lin_ni, lin_o3, to_ni, to_o3, sf_ni, sf_o3, mN = masks_nii(o3hb_n, niiha_n)
sey_si, sey_o3s, lin_si, lin_o3s, sf_si, sf_o3s, mS = masks_sii(o3hb_n, siiha_n)
sey_oi, sey_o3i, lin_oi, lin_o3i, sf_oi, sf_o3i, mO = masks_oi(o3hb_n, oiha_n)

cmapN = ListedColormap(['blue','green','orange','darkred']); cmapN.set_bad('white')
cmapS = ListedColormap(['blue','orange','darkred']); cmapS.set_bad('white')

mpl.rc('font', family='serif', size=14)

fig = plt.figure(figsize=(9,12))

# [NII] BPT
ax = plt.subplot(3,2,1)
ax.plot(sey_ni, sey_o3, '+', color='darkred', ms=5)
ax.plot(lin_ni, lin_o3, '+', color='orange', ms=5)
ax.plot(to_ni , to_o3 , '+', color='green',  ms=5)
ax.plot(sf_ni , sf_o3 , '+', color='blue',   ms=5)
plt.plot(-0.672,0.254,'d',markersize=10,c='black')
plt.plot(-0.9,1.15,'d',markersize=10,c='black')
plt.text(-0.85,1.1,'OH', color='black')
ax.plot(x0, ka, '-k', lw=0.7); ax.plot(x1, kw, '--k', lw=0.7); ax.plot(x2, y2, '-k', lw=0.7)
ax.text(-0.3, 1.2, 'Seyfert'); ax.text(0.1, -0.2, 'LINER'); ax.text(-0.12, -0.8, 'TO'); ax.text(-0.8, -0.8, 'SF')
ax.set_xlabel(r"log ([N II]/H$\alpha)_N$"); ax.set_ylabel(r"log ([O III]/H$\beta)_N$")
ax.set_xlim(-1,0.5); ax.set_ylim(-1,1.5)

ax = plt.subplot(3,2,2)
im = ax.imshow(mN, cmap=cmapN, vmin=0, vmax=3, origin='lower', extent=ext, interpolation='nearest')
cbar = plt.colorbar(im, shrink=1, ticks=np.linspace(0.4,2.6,4))
cbar.ax.set_yticklabels(['SF','TO','LINER','Seyfert'])
plt.plot([0],[0],'+',color='k', markersize=10)
plt.xticks(xticks_vals)
draw_direction_arrows(ax)
plt.ylabel('$\Delta\delta$ (arcsec)')
plt.xlabel('$\\Delta\\alpha$ (arcsec)')


# [SII] BPT
ax = plt.subplot(3,2,3)
ax.plot(sey_si, sey_o3s, '+', color='darkred', ms=5)
ax.plot(lin_si, lin_o3s, '+', color='orange', ms=5)
ax.plot(sf_si , sf_o3s , '+', color='blue',   ms=5)
plt.plot(-0.686,0.254,'d',markersize=10,c='black')
plt.plot(-0.9,1.15,'d',markersize=10,c='black')
plt.text(-0.85,1.1,'OH', color='black')
ax.plot(x00, sf, '-k', lw=0.7); ax.plot(x11, sy, '-k', lw=0.7)
ax.text(-0.3, 1.2, 'Seyfert'); ax.text(0.1, -0.1, 'LINER'); ax.text(-0.6, -0.4, 'SF')
ax.set_xlabel(r"log ([S II]/H$\alpha)_N$"); ax.set_ylabel(r"log ([O III]/H$\beta)_N$")
ax.set_xlim(-1,0.5); ax.set_ylim(-1,1.5)

ax = plt.subplot(3,2,4)
im = ax.imshow(mS, cmap=cmapS, vmin=1, vmax=3, origin='lower', extent=ext, interpolation='nearest')
cbar = plt.colorbar(im, shrink=1, ticks=[1.33,1.99,2.65])
cbar.ax.set_yticklabels(['SF','LINER','Seyfert'])
plt.plot([0],[0],'+',color='k', markersize=10)
plt.xticks(xticks_vals)
plt.ylabel('$\Delta\delta$ (arcsec)')
plt.xlabel('$\\Delta\\alpha$ (arcsec)')

# [OI] BPT
ax = plt.subplot(3,2,5)
ax.plot(sey_oi, sey_o3i, '+', color='darkred', ms=5)
ax.plot(lin_oi, lin_o3i, '+', color='orange', ms=5)
ax.plot(sf_oi , sf_o3i , '+', color='blue',   ms=5)
plt.plot(-1.283,0.254,'d',markersize=10,c='black')
plt.plot(-1.85,1.15,'d',markersize=10,c='black')
plt.text(-1.8,1.1,'OH', color='black')
ax.plot(x33, ls, '-k', lw=0.9); ax.plot(x22, agn, '-k', lw=0.9)
ax.text(-1, 1.2, 'Seyfert'); ax.text(-0.7, -0.1, 'LINER'); ax.text(-1.6, -0.4, 'SF')
ax.set_xlabel(r"log ([O I]/H$\alpha)_N$"); ax.set_ylabel(r"log ([O III]/H$\beta)_N$")
ax.set_xlim(-2,0); ax.set_ylim(-1,1.5)

ax = plt.subplot(3,2,6)
im = ax.imshow(mO, cmap=cmapS, vmin=1, vmax=3, origin='lower', extent=ext, interpolation='nearest')
cbar = plt.colorbar(im, shrink=1, ticks=[1.33,1.99,2.65])
cbar.ax.set_yticklabels(['SF','LINER','Seyfert'])
plt.plot([0],[0],'+',color='k', markersize=10)
plt.xticks(xticks_vals)
plt.ylabel('$\Delta\delta$ (arcsec)')
plt.xlabel('$\\Delta\\alpha$ (arcsec)')


plt.tight_layout()
plt.savefig("iras_bptn_fixed.png", dpi=200)

# --------- BROAD ---------
sey_ni, sey_o3, lin_ni, lin_o3, to_ni, to_o3, sf_ni, sf_o3, mNb = masks_nii(o3hb_b, niiha_b)
sey_si, sey_o3s, lin_si, lin_o3s, sf_si, sf_o3s, mSb = masks_sii(o3hb_b, siiha_b)

cmapNb = ListedColormap(['blue','green','orange','darkred']); cmapNb.set_bad('white')
cmapSb = ListedColormap(['blue','orange','darkred']); cmapSb.set_bad('white')

fig = plt.figure(figsize=(9,8))

# [NII] BPT
ax = plt.subplot(2,2,1)
ax.plot(sey_ni, sey_o3, '+', color='darkred', ms=5)
ax.plot(lin_ni, lin_o3, '+', color='orange', ms=5)
ax.plot(to_ni , to_o3 , '+', color='green',  ms=5)
ax.plot(sf_ni , sf_o3 , '+', color='blue',   ms=5)
plt.plot(-0.732,0.421,'d',markersize=10,c='black')
plt.plot(-0.9,1.15,'d',markersize=10,c='black')
plt.text(-0.85,1.1,'OH', color='black')
ax.plot(x0, ka, '-k', lw=0.7); ax.plot(x1, kw, '--k', lw=0.7); ax.plot(x2, y2, '-k', lw=0.7)
ax.text(-0.3, 1.2, 'Seyfert'); ax.text(0.1, -0.2, 'LINER'); ax.text(-0.12, -0.8, 'TO'); ax.text(-0.8, -0.8, 'SF')
ax.set_xlabel(r"log ([N II]/H$\alpha)_B$"); ax.set_ylabel(r"log ([O III]/H$\beta)_B$")
ax.set_xlim(-1,0.5); ax.set_ylim(-1,1.5)

ax = plt.subplot(2,2,2)
im = ax.imshow(mNb, cmap=cmapNb, vmin=0, vmax=3, origin='lower', extent=ext, interpolation='nearest')
cbar = plt.colorbar(im, shrink=1, ticks=np.linspace(0.4,2.6,4))
cbar.ax.set_yticklabels(['SF','TO','LINER','Seyfert'])
plt.plot([0],[0],'+',color='k', markersize=10)
plt.xticks(xticks_vals)
draw_direction_arrows(ax)
plt.ylabel('$\Delta\delta$ (arcsec)')
plt.xlabel('$\\Delta\\alpha$ (arcsec)')


# [SII] BPT
ax = plt.subplot(2,2,3)
ax.plot(sey_si, sey_o3s, '+', color='darkred', ms=5)
ax.plot(lin_si, lin_o3s, '+', color='orange', ms=5)
ax.plot(sf_si , sf_o3s , '+', color='blue',   ms=5)
plt.plot(-0.263,0.421,'d',markersize=10,c='black')
plt.plot(-0.9,1.15,'d',markersize=10,c='black')
plt.text(-0.85,1.1,'OH', color='black')
ax.plot(x00, sf, '-k', lw=0.7); ax.plot(x11, sy, '-k', lw=0.7)
ax.text(-0.4, 1.2, 'Seyfert'); ax.text(0.1, -0.1, 'LINER'); ax.text(-0.6, -0.4, 'SF')
ax.set_xlabel(r"log ([S II]/H$\alpha)_B$"); ax.set_ylabel(r"log ([O III]/H$\beta)_B$")
ax.set_xlim(-1,0.5); ax.set_ylim(-1,1.5)

ax = plt.subplot(2,2,4)
im = ax.imshow(mSb, cmap=cmapSb, vmin=1, vmax=3, origin='lower', extent=ext, interpolation='nearest')
cbar = plt.colorbar(im, shrink=1, ticks=[1.33,1.99,2.65])
cbar.ax.set_yticklabels(['SF','LINER','Seyfert'])
plt.plot([0],[0],'+',color='k', markersize=10)
plt.xticks(xticks_vals)
plt.ylabel('$\Delta\delta$ (arcsec)')
plt.xlabel('$\\Delta\\alpha$ (arcsec)')


plt.tight_layout()
plt.savefig("iras_bptb_fixed.png", dpi=200)
print("Salvo: iras_bptn_fixed.png, iras_bptb_fixed.png")
print(f"Centro calculado da imagem (coordenadas de pixel): xc={xc:.2f}, yc={yc:.2f}")
