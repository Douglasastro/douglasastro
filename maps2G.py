import numpy as np
from astropy.io import fits
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib as mpl
import copy
import os

# === Abrir o cubo ===
file_path = "cubo_cortado_g.fits"

if not os.path.exists(file_path):
    print(f"Erro: O arquivo FITS '{file_path}' não foi encontrado.")
    exit()

hdul = fits.open(file_path)

flux = hdul['FLUX_M'].data        # (Lambda, Y, X) -> (18, 320, 325)
solution = hdul['SOLUTION'].data  # (Parameters, Y, X) -> (54, 320, 325)
parnames = hdul['PARNAMES'].data  # nomes de parâmetros para mapear índices
model = hdul['MODEL'].data
fitspec = hdul['FITSPEC'].data

# Get actual line names from parnames for dynamic indexing
linhas = [par.strip() for par in parnames.field(0)[::3]]

# === Estimar centro e escala ===
xc = flux.shape[2] // 2
yc = flux.shape[1] // 2
scale = 0.2

# Inverter APENAS o eixo X (negativos à direita, positivos à esquerda)
extent = [(flux.shape[2] - xc) * scale, -(xc) * scale,
          -(yc) * scale, (flux.shape[1] - yc) * scale]

# === Criar pastas ===
os.makedirs("mapas_componentes", exist_ok=True)
os.makedirs("diagramas_bpt", exist_ok=True)

# === Paletas para Mapas ===
cmap_flux = copy.copy(plt.cm.gist_heat); cmap_flux.set_bad('gainsboro')
cmap_vel  = copy.copy(plt.cm.jet);       cmap_vel.set_bad('gainsboro')
cmap_sig  = copy.copy(plt.cm.inferno);   cmap_sig.set_bad('gainsboro')

# === Função para extrair mapas ===
def get_maps(idx):
    """
    Extracts amplitude, velocity, and sigma maps for a given parameter index.
    """
    amp = solution[3*idx, :, :]
    vel = solution[3*idx + 1, :, :]
    sig = solution[3*idx + 2, :, :]
    return amp, vel, sig

# === Calcular ruído (sigma do resíduo) ===
residuals = fitspec - model
std_noise = np.nanstd(residuals)

# === Coordenadas e raio ===
yy, xx = np.indices((flux.shape[1], flux.shape[2]))
r = np.sqrt((xx - xc)**2 + (yy - yc)**2) * scale

# === Velocidade sistêmica (usando NII_6583) ===
systemic = 0.0
if 'NII_6583' in linhas:
    idx_ref = linhas.index('NII_6583')
    v_ref = get_maps(idx_ref)[1]
    central_mask = r < 0.5
    if np.any(central_mask):
        systemic = np.nanmean(v_ref[central_mask])
    else:
        print("Warning: No pixels in central region for systemic velocity calculation")
print(f"Velocidade sistêmica estimada: {systemic:.2f} km/s")

# --- DEFINIÇÃO DOS LIMITES POR TIPO DE LINHA PARA PLOTAGEM DE MAPAS ---
narrow_lines_for_map_limits = [
    'OIII_5007', 'OIII_4959', 'Hb_4861', 'NII_6583', 'NII_6548', 'Ha_6563',
    'SII_6716', 'SII_6731', 'OI_6300', 'OI_6363', 'HeI_5876'
]
broad_lines_for_map_limits = [ln for ln in linhas if ln.endswith('b')]
narrow_lines_for_map_limits = sorted(list(set(narrow_lines_for_map_limits) - set(broad_lines_for_map_limits)))
broad_lines_for_map_limits  = sorted(list(set(broad_lines_for_map_limits)))

limits = {
    'narrow': {'vel_min': -150, 'vel_max': 150, 'sig_min': 20, 'sig_max': 200},
    'broad':  {'vel_min': -250, 'vel_max': 250, 'sig_min': 20, 'sig_max': 350},
}

# === PREPARAÇÃO DOS DADOS PARA OS DIAGRAMAS BPT ===
# mapeia nomes base -> (narrow, broad) se existirem
bpt_line_components = {
    'OIII_5007': {'narrow': 'OIII_5007', 'broad': 'OIII_5007b' if 'OIII_5007b' in linhas else None},
    'Hb_4861':   {'narrow': 'Hb_4861',   'broad': 'Hb_4861b'   if 'Hb_4861b'   in linhas else None},
    'NII_6583':  {'narrow': 'NII_6583',  'broad': 'NII_6583b'  if 'NII_6583b'  in linhas else None},
    'Ha_6563':   {'narrow': 'Ha_6563',   'broad': 'Ha_6563b'   if 'Ha_6563b'   in linhas else None},
    'SII_6716':  {'narrow': 'SII_6716',  'broad': 'SII_6716b'  if 'SII_6716b'  in linhas else None},
    'SII_6731':  {'narrow': 'SII_6731',  'broad': 'SII_6731b'  if 'SII_6731b'  in linhas else None},
    'OI_6300':   {'narrow': 'OI_6300',   'broad': 'OI_6300b'   if 'OI_6300b'   in linhas else None},
}

# --- Function to get a flux map for a specific component (narrow/broad) ---
def get_flux_map_for_bpt(line_base_name, component_type, sn_cut_value):
    """
    Retrieves the flux map for a given line component (narrow/broad) and applies S/N cut.
    Returns a 2D numpy array of fluxes or NaNs.
    """
    line_name_in_parnames = bpt_line_components.get(line_base_name, {}).get(component_type)
    if line_name_in_parnames and line_name_in_parnames in linhas:
        idx = linhas.index(line_name_in_parnames)
        amp, _, _ = get_maps(idx)
        amp_sn_cut = np.where(amp > sn_cut_value, amp, np.nan)
        return amp_sn_cut
    else:
        return np.full(flux.shape[1:3], np.nan)

# Coleta mapas de fluxo necessários (narrow/broad)
bpt_flux_maps = {'narrow': {}, 'broad': {}}
sn_threshold = 3 * std_noise  # limiar de S/N

# Populate narrow flux maps
for base_name in bpt_line_components.keys():
    bpt_flux_maps['narrow'][base_name] = get_flux_map_for_bpt(base_name, 'narrow', sn_threshold)

# Populate broad flux maps
for base_name in bpt_line_components.keys():
    bpt_flux_maps['broad'][base_name] = get_flux_map_for_bpt(base_name, 'broad', sn_threshold)

# Combina [SII] para narrow e broad
ny, nx = flux.shape[1], flux.shape[2]  # dimensões espaciais Y, X
sii_n_6716 = bpt_flux_maps['narrow'].get('SII_6716', np.full((ny, nx), np.nan))
sii_n_6731 = bpt_flux_maps['narrow'].get('SII_6731', np.full((ny, nx), np.nan))
bpt_flux_maps['narrow']['SII_total'] = np.nansum([sii_n_6716, sii_n_6731], axis=0)

sii_b_6716 = bpt_flux_maps['broad'].get('SII_6716', np.full((ny, nx), np.nan))
sii_b_6731 = bpt_flux_maps['broad'].get('SII_6731', np.full((ny, nx), np.nan))
bpt_flux_maps['broad']['SII_total'] = np.nansum([sii_b_6716, sii_b_6731], axis=0)

# === CALCULATE BPT RATIO MAPS (com máscara conjunta de S/N) ===
def ratio_map(num, den, sn_cut):
    """
    Cria mapa de log10(num/den) usando máscara conjunta de S/N:
    exige num > sn_cut e den > sn_cut no mesmo pixel.
    """
    out = np.full_like(num, np.nan, dtype=float)
    m = np.isfinite(num) & np.isfinite(den) & (num > sn_cut) & (den > sn_cut)
    out[m] = np.log10(num[m] / den[m])
    return out

# Razões NARROW
razao_oiii_n = ratio_map(bpt_flux_maps['narrow']['OIII_5007'], bpt_flux_maps['narrow']['Hb_4861'], sn_threshold)
razao_nii_n  = ratio_map(bpt_flux_maps['narrow']['NII_6583'],  bpt_flux_maps['narrow']['Ha_6563'], sn_threshold)
razao_oi_n   = ratio_map(bpt_flux_maps['narrow']['OI_6300'],   bpt_flux_maps['narrow']['Ha_6563'], sn_threshold)
razao_sii_n  = ratio_map(bpt_flux_maps['narrow']['SII_total'], bpt_flux_maps['narrow']['Ha_6563'], sn_threshold)

# Razões BROAD
razao_oiii_b = ratio_map(bpt_flux_maps['broad']['OIII_5007'], bpt_flux_maps['broad']['Hb_4861'], sn_threshold)
razao_nii_b  = ratio_map(bpt_flux_maps['broad']['NII_6583'],  bpt_flux_maps['broad']['Ha_6563'], sn_threshold)
razao_sii_b  = ratio_map(bpt_flux_maps['broad']['SII_total'], bpt_flux_maps['broad']['Ha_6563'], sn_threshold)

# === CÁLCULO E PLOTAGEM DOS MAPAS DE EXTINÇÃO (A_V) ===
print("🔧 Calculando e salvando mapas de extinção (A_V)...")

f_ha_n = bpt_flux_maps['narrow']['Ha_6563']
f_hb_n = bpt_flux_maps['narrow']['Hb_4861']
f_ha_b = bpt_flux_maps['broad']['Ha_6563']
f_hb_b = bpt_flux_maps['broad']['Hb_4861']

# Índice de Balmer
ha_hb_n = f_ha_n / f_hb_n
ha_hb_b = f_ha_b / f_hb_b

# Parâmetros CCM
f_hb_ccm = 1.164
f_ha_ccm = 0.818
Rv = 3.1
ha_hb_int = 2.86  # recombinação case B

# Cálculo do E(B-V) e A_V
E_bv_n = 2.5 * np.log10(ha_hb_n / ha_hb_int) / (Rv * (f_hb_ccm - f_ha_ccm))
E_bv_b = 2.5 * np.log10(ha_hb_b / ha_hb_int) / (Rv * (f_hb_ccm - f_ha_ccm))
Av_n = Rv * E_bv_n
Av_b = Rv * E_bv_b

# Plotagem de A_V
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.title(r'$A_{V_{N}}$')
vmin, vmax = 0, 3
plt.imshow(Av_n, origin='lower', extent=extent, cmap='hot', vmin=vmin, vmax=vmax)
# ADICIONANDO CONTORNOS
plt.contour(Av_n, levels=5, colors='white', origin='lower', extent=extent, linewidths=0.5)
plt.colorbar(shrink=1, ticks=np.linspace(vmin, vmax, 5))
plt.plot(0, 0, '+k', markersize=6)
plt.xlabel(r'$\Delta \alpha$ (arcsec)')
plt.ylabel(r'$\Delta \delta$ (arcsec)')

plt.subplot(1, 2, 2)
plt.title(r'$A_{V_{B}}$')
vmin, vmax = 0, 3
plt.imshow(Av_b, origin='lower', extent=extent, cmap='hot', vmin=vmin, vmax=vmax)
# ADICIONANDO CONTORNOS
plt.contour(Av_b, levels=5, colors='white', origin='lower', extent=extent, linewidths=0.5)
plt.colorbar(shrink=1, ticks=np.linspace(vmin, vmax, 5))
plt.plot(0, 0, '+k', markersize=6)
plt.xlabel(r'$\Delta \alpha$ (arcsec)')

plt.tight_layout()
plt.savefig("diagramas_bpt/mapas_extincao_av.png")
plt.close()

# === BPT DIAGNOSTIC LINES (curvas) ... (código BPT omitido por ser longo e sem contour)

# === BPT DIAGNOSTIC LINES (curvas) ===
# OIII vs NII
x0_nii = np.arange(135) * 0.01 - 1.49
with np.errstate(divide='ignore'):
    ka_nii = 0.61 / (x0_nii - 0.05) + 1.3
x1_nii = np.arange(200) * 0.01 - 1.49
with np.errstate(divide='ignore'):
    kw_nii = 0.61 / (x1_nii - 0.47) + 1.19
x2_nii = np.arange(200) * 0.01 - 0.1999
y2_nii = 1.01 * x2_nii + 0.48

# OIII vs OI
x22_oi = np.linspace(-2, -0.7)
x33_oi = np.linspace(-1.12, 1)
with np.errstate(divide='ignore'):
    agn_oi = 0.73 / (x22_oi + 0.59) + 1.33
ls_oi  = 1.18 * x33_oi + 1.30

# OIII vs SII
x00_sii = np.linspace(-1, 0.2)
x11_sii = np.linspace(-0.315, 1.5)
with np.errstate(divide='ignore'):
    sf_sii  = 0.72 / (x00_sii - 0.32) + 1.30
sy_sii  = 1.89 * x11_sii + 0.76

# === BPT CLASSIFICATION MASKS - NARROW COMPONENTS ===
mask0_n = np.full((ny, nx), np.nan)  # NII/Ha
mask1_n = np.full((ny, nx), np.nan)  # SII/Ha
mask2_n = np.full((ny, nx), np.nan)  # OI/Ha

for i in range(ny):
    for j in range(nx):
        oiii_hb_val = razao_oiii_n[i, j]
        nii_ha_val  = razao_nii_n[i, j]
        if not np.isnan(oiii_hb_val) and not np.isnan(nii_ha_val):
            kewley_nii_val = (0.61 / (nii_ha_val - 0.47)) + 1.19 if (nii_ha_val - 0.47) > 0 else np.inf
            kauffmann_nii_val = (0.61 / (nii_ha_val - 0.05)) + 1.3  if (nii_ha_val - 0.05) > 0 else np.inf
            cid_fernandes_val = (1.01 * nii_ha_val) + 0.48
            if oiii_hb_val >= kewley_nii_val and oiii_hb_val >= cid_fernandes_val:
                mask0_n[i, j] = 3
            elif oiii_hb_val >= kewley_nii_val and oiii_hb_val < cid_fernandes_val:
                mask0_n[i, j] = 2
            elif oiii_hb_val < kewley_nii_val and oiii_hb_val >= kauffmann_nii_val:
                mask0_n[i, j] = 1
            elif oiii_hb_val < kauffmann_nii_val:
                mask0_n[i, j] = 0

        sii_ha_val = razao_sii_n[i, j]
        if not np.isnan(oiii_hb_val) and not np.isnan(sii_ha_val):
            kewley_sii_val = (0.72 / (sii_ha_val - 0.32)) + 1.30 if (sii_ha_val - 0.32) > 0 else np.inf
            sy_sii_val = (1.89 * sii_ha_val) + 0.76
            if oiii_hb_val >= kewley_sii_val and oiii_hb_val >= sy_sii_val:
                mask1_n[i, j] = 3
            elif (sii_ha_val >= 0.3 and oiii_hb_val <= kewley_sii_val and oiii_hb_val < sy_sii_val) or \
                 (sii_ha_val < 0.3 and oiii_hb_val >= kewley_sii_val and oiii_hb_val < sy_sii_val):
                mask1_n[i, j] = 2
            elif oiii_hb_val < kewley_sii_val:
                mask1_n[i, j] = 1

        oi_ha_val = razao_oi_n[i, j]
        if not np.isnan(oiii_hb_val) and not np.isnan(oi_ha_val):
            agn_oi_val = (0.73 / (oi_ha_val + 0.59)) + 1.33 if (oi_ha_val + 0.59) > 0 else np.inf
            ls_oi_val  = (1.18 * oi_ha_val) + 1.30
            if oiii_hb_val >= agn_oi_val and oiii_hb_val > ls_oi_val:
                mask2_n[i, j] = 3
            elif oi_ha_val <= -0.590 and oiii_hb_val >= agn_oi_val and oiii_hb_val <= ls_oi_val:
                mask2_n[i, j] = 2
            elif oi_ha_val < -0.8 and oiii_hb_val < agn_oi_val:
                mask2_n[i, j] = 1

# === BPT CLASSIFICATION MASKS - BROAD COMPONENTS ===
mask0_b = np.full((ny, nx), np.nan)  # NII/Ha broad
mask1_b = np.full((ny, nx), np.nan)  # SII/Ha broad

for i in range(ny):
    for j in range(nx):
        oiii_hb_val = razao_oiii_b[i, j]
        nii_ha_val = razao_nii_b[i, j]
        if not np.isnan(oiii_hb_val) and not np.isnan(nii_ha_val):
            kewley_nii_val = (0.61 / (nii_ha_val - 0.47)) + 1.19 if (nii_ha_val - 0.47) > 0 else np.inf
            kauffmann_nii_val = (0.61 / (nii_ha_val - 0.05)) + 1.3  if (nii_ha_val - 0.05) > 0 else np.inf
            cid_fernandes_val = (1.01 * nii_ha_val) + 0.48
            if nii_ha_val < 0.47 and oiii_hb_val >= kewley_nii_val and oiii_hb_val > cid_fernandes_val:
                mask0_b[i, j] = 3
            elif nii_ha_val >= 0.47 and oiii_hb_val <= kewley_nii_val and oiii_hb_val > cid_fernandes_val:
                mask0_b[i, j] = 3
            elif nii_ha_val < 0.47 and oiii_hb_val >= kewley_nii_val and oiii_hb_val <= cid_fernandes_val:
                mask0_b[i, j] = 2
            elif nii_ha_val >= 0.47 and oiii_hb_val <= kewley_nii_val and oiii_hb_val <= cid_fernandes_val:
                mask0_b[i, j] = 2
            elif oiii_hb_val < kewley_nii_val and oiii_hb_val >= kauffmann_nii_val:
                mask0_b[i, j] = 1
            elif nii_ha_val < 0.06 and oiii_hb_val <= kauffmann_nii_val:
                mask0_b[i, j] = 0

        sii_ha_val = razao_sii_b[i, j]
        if not np.isnan(oiii_hb_val) and not np.isnan(sii_ha_val):
            kewley_sii_val = (0.72 / (sii_ha_val - 0.32)) + 1.30 if (sii_ha_val - 0.32) > 0 else np.inf
            sy_sii_val = (1.89 * sii_ha_val) + 0.76
            if oiii_hb_val >= kewley_sii_val and oiii_hb_val >= sy_sii_val:
                mask1_b[i, j] = 3
            elif (sii_ha_val < 0.3 and oiii_hb_val >= kewley_sii_val and oiii_hb_val < sy_sii_val) or \
                 (sii_ha_val >= 0.3 and oiii_hb_val <= kewley_sii_val and oiii_hb_val < sy_sii_val):
                mask1_b[i, j] = 2
            elif sii_ha_val < 0.3 and oiii_hb_val < kewley_sii_val:
                mask1_b[i, j] = 1

# --- PLOTTING MAPS (flux, vel, sigma) ---
print("🔧 Gerando mapas de fluxo, velocidade e sigma...")
for idx, nome in enumerate(linhas):
    amp, vel, sig = get_maps(idx)
    vel = vel - systemic
    sn_mask = amp > 3 * std_noise
    amp_filtered = np.where(sn_mask, amp, np.nan)
    vel_filtered = np.where(sn_mask, vel, np.nan)
    sig_filtered = np.where(sn_mask, sig, np.nan)

    line_type_tag = ""
    current_limits = limits['narrow']
    if nome in narrow_lines_for_map_limits:
        line_type_tag = "Estreita"
    elif nome in broad_lines_for_map_limits:
        current_limits = limits['broad']
        line_type_tag = "Larga"
    
    # Flux Map
    plt.figure(figsize=(5, 4))
    data_to_plot = np.log10(amp_filtered)
    plt.imshow(data_to_plot, cmap=cmap_flux, origin='lower', extent=extent)
    # ADICIONANDO CONTORNOS
    plt.contour(data_to_plot, levels=5, colors='white', origin='lower', extent=extent, linewidths=0.5)
    plt.title(f"Fluxo log({nome})")
    plt.colorbar(shrink=0.8, label='log(Fluxo)')
    plt.xlabel("Δα (arcsec)")
    plt.ylabel("Δδ (arcsec)")
    plt.plot([0], [0], '+', color='k', markersize=5, markeredgewidth=1)
    plt.tight_layout()
    plt.savefig(f"mapas_componentes/map_{nome}_flux.png")
    plt.close()

    # Velocity Map
    plt.figure(figsize=(5, 4))
    data_to_plot = vel_filtered
    plt.imshow(data_to_plot, cmap=cmap_vel, origin='lower', extent=extent,
               vmin=current_limits['vel_min'], vmax=current_limits['vel_max'])
    # ADICIONANDO CONTORNOS
    plt.contour(data_to_plot, levels=5, colors='white', origin='lower', extent=extent, linewidths=0.5)
    plt.title(f"Velocidade {nome} ({line_type_tag}) (km/s)")
    plt.colorbar(shrink=0.8, label='km/s')
    plt.xlabel("Δα (arcsec)")
    plt.ylabel("Δδ (arcsec)")
    plt.plot([0], [0], '+', color='k', markersize=5, markeredgewidth=1)
    plt.tight_layout()
    plt.savefig(f"mapas_componentes/map_{nome}_vel.png")
    plt.close()

    # Sigma Map
    plt.figure(figsize=(5, 4))
    data_to_plot = sig_filtered
    plt.imshow(data_to_plot, cmap=cmap_sig, origin='lower', extent=extent,
               vmin=current_limits['sig_min'], vmax=current_limits['sig_max'])
    # ADICIONANDO CONTORNOS
    plt.contour(data_to_plot, levels=5, colors='white', origin='lower', extent=extent, linewidths=0.5)
    plt.title(f"Sigma {nome} ({line_type_tag}) (km/s)")
    plt.colorbar(shrink=0.8, label='km/s')
    plt.xlabel("Δα (arcsec)")
    plt.ylabel("Δδ (arcsec)")
    plt.plot([0], [0], '+', color='k', markersize=5, markeredgewidth=1)
    plt.tight_layout()
    plt.savefig(f"mapas_componentes/map_{nome}_sigma.png")
    plt.close()

# --- MAPAS DAS RAZÕES ENTRE LINHAS ---
print("🔧 Gerando mapas das razões entre linhas...")
def plot_ratio_map(data, title, filename, extent, cmap=plt.cm.plasma, vrange=None):
    plt.figure(figsize=(5, 4))
    if vrange is None:
        vmin, vmax = np.nanpercentile(data, [2, 98])
    else:
        vmin, vmax = vrange
    ticks = np.linspace(vmin, vmax, 5)
    
    # Adicionando o imshow
    plt.imshow(data, cmap=cmap, origin='lower', extent=extent, vmin=vmin, vmax=vmax)
    
    # ADICIONANDO CONTORNOS: usar a mesma 'data', 'origin' e 'extent'
    plt.contour(data, levels=5, colors='white', origin='lower', extent=extent, linewidths=0.5)
    
    plt.plot(0, 0, '+k', markersize=6)
    plt.colorbar(shrink=0.9, ticks=ticks, format="%.2f")
    plt.title(title)
    plt.xlabel("Δα (arcsec)")
    plt.ylabel("Δδ (arcsec)")
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

# Faixas sugeridas (ajuste conforme seus dados)
VR_NII  = (-0.9, 0)
VR_OIII = (-0.9, 0.2)
VR_OI   = (-1.5, -0.7)
VR_SII  = (-1.2, 0)

# Mapas narrow
plot_ratio_map(razao_nii_n,  "log([N II]/Hα)_N", "diagramas_bpt/iras_lines_nii_n.png",  extent, vrange=VR_NII)
plot_ratio_map(razao_oiii_n, "log([O III]/Hβ)_N", "diagramas_bpt/iras_lines_oiii_n.png", extent, vrange=VR_OIII)
plot_ratio_map(razao_oi_n,   "log([O I]/Hα)_N",  "diagramas_bpt/iras_lines_oi_n.png",   extent, vrange=VR_OI)
plot_ratio_map(razao_sii_n,  "log([S II]/Hα)_N", "diagramas_bpt/iras_lines_sii_n.png",  extent, vrange=VR_SII)

# Mapas broad
plot_ratio_map(razao_nii_b,  "log([N II]/Hα)_B", "diagramas_bpt/iras_lines_nii_b.png",  extent, vrange=VR_NII)
plot_ratio_map(razao_oiii_b, "log([O III]/Hβ)_B", "diagramas_bpt/iras_lines_oiii_b.png", extent, vrange=VR_OIII)
plot_ratio_map(razao_sii_b,  "log([S II]/Hα)_B", "diagramas_bpt/iras_lines_sii_b.png",  extent, vrange=VR_SII)


# === Contagem de classificações por máscara ===
def count_classes(mask, label):
    print(f"Contagem para {label}:")
    classes = {0: 'SF', 1: 'TO', 2: 'LINER', 3: 'Seyfert'}
    for i in range(4):
        count = np.nansum(mask == i)
        print(f"  {classes.get(i, 'Desconhecido')}: {int(count)}")
    print()

count_classes(mask0_n, "BPT [NII]/Hα (narrow)")
count_classes(mask1_n, "BPT [SII]/Hα (narrow)")
count_classes(mask2_n, "BPT [OI]/Hα (narrow)")
count_classes(mask0_b, "BPT [NII]/Hα (broad)")
count_classes(mask1_b, "BPT [SII]/Hα (broad)")

# ===================== DIAGRAMAS BPT EM ESTILO DISPERSÃO =====================
# Usando diretamente bpt_flux_maps (sem 'filt')
f_hb_n    = bpt_flux_maps['narrow']['Hb_4861']
f_oiii_n  = bpt_flux_maps['narrow']['OIII_5007']
f_ha_n    = bpt_flux_maps['narrow']['Ha_6563']
f_nii_n   = bpt_flux_maps['narrow']['NII_6583']
f_oi_n    = bpt_flux_maps['narrow']['OI_6300']
f_sii_n   = bpt_flux_maps['narrow']['SII_6716']
f_sii_n31 = bpt_flux_maps['narrow']['SII_6731']

f_hb_b    = bpt_flux_maps['broad']['Hb_4861']
f_oiii_b  = bpt_flux_maps['broad']['OIII_5007']
f_ha_b    = bpt_flux_maps['broad']['Ha_6563']
f_nii_b   = bpt_flux_maps['broad']['NII_6583']
f_sii_b   = bpt_flux_maps['broad']['SII_6716']
f_sii_b31 = bpt_flux_maps['broad']['SII_6731']

# Razões (dispersão)
o3hb_n  = np.log10(f_oiii_n / f_hb_n)
niiha_n = np.log10(f_nii_n  / f_ha_n)
oiha_n  = np.log10(f_oi_n   / f_ha_n)
siiha_n = np.log10((f_sii_n + f_sii_n31) / f_ha_n)

o3hb_b  = np.log10(f_oiii_b / f_hb_b)
niiha_b = np.log10(f_nii_b  / f_ha_b)
siiha_b = np.log10((f_sii_b + f_sii_b31) / f_ha_b)

# Funções para separar por classes via curvas teóricas
def masks_nii(o3hb, niiha):
    m = np.full_like(o3hb, np.nan)
    with np.errstate(divide='ignore'):
        k1 = 0.61/(niiha-0.47)+1.19
        k2 = 0.61/(niiha-0.05)+1.3
    cf = 1.01*niiha+0.48
    sey_o3 = np.where((o3hb >= k1) & (o3hb >= cf), o3hb, np.nan)
    sey_ni = np.where(~np.isnan(sey_o3), niiha, np.nan); m[~np.isnan(sey_o3)] = 3
    lin_o3 = np.where((o3hb >= k1) & (o3hb <= cf), o3hb, np.nan)
    lin_ni = np.where(~np.isnan(lin_o3), niiha, np.nan); m[~np.isnan(lin_o3)] = 2
    to_o3  = np.where((o3hb <  k1) & (o3hb >= k2), o3hb, np.nan)
    to_ni  = np.where(~np.isnan(to_o3),  niiha, np.nan);   m[~np.isnan(to_o3)]  = 1
    sf_o3  = np.where(o3hb <= k2, o3hb, np.nan)
    sf_ni  = np.where(~np.isnan(sf_o3),  niiha, np.nan);   m[~np.isnan(sf_o3)]  = 0
    return (sey_ni, sey_o3, lin_ni, lin_o3, to_ni, to_o3, sf_ni, sf_o3, m)

def masks_sii(o3hb, siiha):
    m = np.full_like(o3hb, np.nan)
    with np.errstate(divide='ignore'):
        k = 0.72/(siiha-0.32)+1.30
    sy = 1.89*siiha+0.76
    sey_o3 = np.where((o3hb >= k) & (o3hb >= sy), o3hb, np.nan)
    sey_si = np.where(~np.isnan(sey_o3), siiha, np.nan); m[~np.isnan(sey_o3)] = 3
    lin_o3 = np.where(((siiha < 0.3) & (o3hb >= k) & (o3hb < sy)) |
                      ((siiha >= 0.3) & (o3hb <= k) & (o3hb < sy)), o3hb, np.nan)
    lin_si = np.where(~np.isnan(lin_o3), siiha, np.nan); m[~np.isnan(lin_o3)] = 2
    sf_o3  = np.where((siiha < 0.3) & (o3hb < k), o3hb, np.nan)
    sf_si  = np.where(~np.isnan(sf_o3),  siiha, np.nan); m[~np.isnan(sf_o3)]  = 1
    return (sey_si, sey_o3, lin_si, lin_o3, sf_si, sf_o3, m)

def masks_oi(o3hb, oiha):
    m = np.full_like(o3hb, np.nan)
    with np.errstate(divide='ignore'):
        agn = 0.73/(oiha+0.59)+1.33
    ls = 1.18*oiha+1.30
    sey_o3 = np.where((o3hb >= agn) & (o3hb > ls), o3hb, np.nan)
    sey_oi = np.where(~np.isnan(sey_o3), oiha, np.nan); m[~np.isnan(sey_o3)] = 3
    lin_o3 = np.where((oiha <= -0.59) & (o3hb >= agn) & (o3hb <= ls), o3hb, np.nan)
    lin_oi = np.where(~np.isnan(lin_o3), oiha, np.nan); m[~np.isnan(lin_o3)] = 2
    sf_o3  = np.where((oiha < -0.8) & (o3hb < agn), o3hb, np.nan)
    sf_oi  = np.where(~np.isnan(sf_o3),  oiha, np.nan); m[~np.isnan(sf_o3)]  = 1
    return (sey_oi, sey_o3, lin_oi, lin_o3, sf_oi, sf_o3, m)

# Cores de classes
cmapN  = ListedColormap(['blue','green','orange','darkred']); cmapN.set_bad('white')
cmapS  = ListedColormap(['blue','orange','darkred']);          cmapS.set_bad('white')
cmapNb = ListedColormap(['blue','green','orange','darkred']);  cmapNb.set_bad('white')
cmapSb = ListedColormap(['blue','orange','darkred']);          cmapSb.set_bad('white')

mpl.rc('font', family='serif', size=14)

# --------- NARROW ---------
sey_ni, sey_o3, lin_ni, lin_o3, to_ni, to_o3, sf_ni, sf_o3, mN  = masks_nii(o3hb_n,  niiha_n)
sey_si, sey_o3s, lin_si, lin_o3s, sf_si, sf_o3s, mS             = masks_sii(o3hb_n,  siiha_n)
sey_oi, sey_o3i, lin_oi, lin_o3i, sf_oi, sf_o3i, mO             = masks_oi(o3hb_n,   oiha_n)

fig = plt.figure(figsize=(9,12))

# [NII] BPT
ax = plt.subplot(3,2,1)
ax.plot(sey_ni, sey_o3, '+', color='darkred', ms=5)
ax.plot(lin_ni, lin_o3, '+', color='orange', ms=5)
ax.plot(to_ni , to_o3 , '+', color='green',  ms=5)
ax.plot(sf_ni , sf_o3 , '+', color='blue',   ms=5)
ax.plot(x0_nii, ka_nii, '-k', lw=0.7); ax.plot(x1_nii, kw_nii, '--k', lw=0.7); ax.plot(x2_nii, y2_nii, '-k', lw=0.7)
ax.text(-0.3, 1.2, 'Seyfert'); ax.text(0.1, -0.2, 'LINER'); ax.text(-0.12, -0.8, 'TO'); ax.text(-0.8, -0.8, 'SF')
ax.set_xlabel(r"log ([N II]/H$\alpha)_N$"); ax.set_ylabel(r"log ([O III]/H$\beta)_N$")
ax.set_xlim(-1,0.5); ax.set_ylim(-1,1.5)

ax = plt.subplot(3,2,2)
im = ax.imshow(mN, cmap=cmapN, vmin=0, vmax=3, origin='lower', extent=extent, interpolation='nearest')
cbar = plt.colorbar(im, shrink=1, ticks=np.linspace(0.4,2.6,4))
cbar.ax.set_yticklabels(['SF','TO','LINER','Seyfert'])
plt.plot([0],[0],'+',color='k', markersize=10)
plt.ylabel('$\Delta\delta$ (arcsec)')
plt.xlabel('$\\Delta\\alpha$ (arcsec)')

# [SII] BPT
ax = plt.subplot(3,2,3)
ax.plot(sey_si, sey_o3s, '+', color='darkred', ms=5)
ax.plot(lin_si, lin_o3s, '+', color='orange', ms=5)
ax.plot(sf_si , sf_o3s , '+', color='blue',   ms=5)
ax.plot(x00_sii, sf_sii, '-k', lw=0.7); ax.plot(x11_sii, sy_sii, '-k', lw=0.7)
ax.text(-0.3, 1.2, 'Seyfert'); ax.text(0.1, -0.1, 'LINER'); ax.text(-0.6, -0.4, 'SF')
ax.set_xlabel(r"log ([S II]/H$\alpha)_N$"); ax.set_ylabel(r"log ([O III]/H$\beta)_N$")
ax.set_xlim(-1,0.5); ax.set_ylim(-1,1.5)

ax = plt.subplot(3,2,4)
im = ax.imshow(mS, cmap=cmapS, vmin=1, vmax=3, origin='lower', extent=extent, interpolation='nearest')
cbar = plt.colorbar(im, shrink=1, ticks=[1.33,1.99,2.65])
cbar.ax.set_yticklabels(['SF','LINER','Seyfert'])
plt.plot([0],[0],'+',color='k', markersize=10)
plt.ylabel('$\Delta\delta$ (arcsec)')
plt.xlabel('$\\Delta\\alpha$ (arcsec)')

# [OI] BPT
ax = plt.subplot(3,2,5)
ax.plot(sey_oi, sey_o3i, '+', color='darkred', ms=5)
ax.plot(lin_oi, lin_o3i, '+', color='orange', ms=5)
ax.plot(sf_oi , sf_o3i , '+', color='blue',   ms=5)
ax.plot(x33_oi, ls_oi, '-k', lw=0.9); ax.plot(x22_oi, agn_oi, '-k', lw=0.9)
ax.text(-1, 1.2, 'Seyfert'); ax.text(-0.7, -0.1, 'LINER'); ax.text(-1.6, -0.4, 'SF')
ax.set_xlabel(r"log ([O I]/H$\alpha)_N$"); ax.set_ylabel(r"log ([O III]/H$\beta)_N$")
ax.set_xlim(-2,0); ax.set_ylim(-1,1.5)

ax = plt.subplot(3,2,6)
im = ax.imshow(mO, cmap=cmapS, vmin=1, vmax=3, origin='lower', extent=extent, interpolation='nearest')
cbar = plt.colorbar(im, shrink=1, ticks=[1.33,1.99,2.65])
cbar.ax.set_yticklabels(['SF','LINER','Seyfert'])
plt.plot([0],[0],'+',color='k', markersize=10)
plt.ylabel('$\Delta\delta$ (arcsec)')
plt.xlabel('$\\Delta\\alpha$ (arcsec)')

plt.tight_layout()
plt.savefig("iras_bptn_fixed.png", dpi=200)

# --------- BROAD ---------
sey_ni_b, sey_o3_b, lin_ni_b, lin_o3_b, to_ni_b, to_o3_b, sf_ni_b, sf_o3_b, mNb = masks_nii(o3hb_b, niiha_b)
sey_si_b, sey_o3s_b, lin_si_b, lin_o3s_b, sf_si_b, sf_o3s_b, mSb = masks_sii(o3hb_b, siiha_b)

fig = plt.figure(figsize=(9,8))

# [NII] BPT
ax = plt.subplot(2,2,1)
ax.plot(sey_ni_b, sey_o3_b, '+', color='darkred', ms=5)
ax.plot(lin_ni_b, lin_o3_b, '+', color='orange', ms=5)
ax.plot(to_ni_b , to_o3_b , '+', color='green',  ms=5)
ax.plot(sf_ni_b , sf_o3_b , '+', color='blue',   ms=5)
ax.plot(x0_nii, ka_nii, '-k', lw=0.7); ax.plot(x1_nii, kw_nii, '--k', lw=0.7); ax.plot(x2_nii, y2_nii, '-k', lw=0.7)
ax.text(-0.3, 1.2, 'Seyfert'); ax.text(0.1, -0.2, 'LINER'); ax.text(-0.12, -0.8, 'TO'); ax.text(-0.8, -0.8, 'SF')
ax.set_xlabel(r"log ([N II]/H$\alpha)_B$"); ax.set_ylabel(r"log ([O III]/H$\beta)_B$")
ax.set_xlim(-1,0.5); ax.set_ylim(-1,1.5)

ax = plt.subplot(2,2,2)
im = ax.imshow(mNb, cmap=cmapNb, vmin=0, vmax=3, origin='lower', extent=extent, interpolation='nearest')
cbar = plt.colorbar(im, shrink=1, ticks=np.linspace(0.4,2.6,4))
cbar.ax.set_yticklabels(['SF','TO','LINER','Seyfert'])
plt.plot([0],[0],'+',color='k', markersize=10)
plt.ylabel('$\Delta\delta$ (arcsec)')
plt.xlabel('$\\Delta\\alpha$ (arcsec)')

# [SII] BPT
ax = plt.subplot(2,2,3)
ax.plot(sey_si_b, sey_o3s_b, '+', color='darkred', ms=5)
ax.plot(lin_si_b, lin_o3s_b, '+', color='orange', ms=5)
ax.plot(sf_si_b , sf_o3s_b , '+', color='blue',   ms=5)
ax.plot(x00_sii, sf_sii, '-k', lw=0.7); ax.plot(x11_sii, sy_sii, '-k', lw=0.7)
ax.text(-0.4, 1.2, 'Seyfert'); ax.text(0.1, -0.1, 'LINER'); ax.text(-0.6, -0.4, 'SF')
ax.set_xlabel(r"log ([S II]/H$\alpha)_B$"); ax.set_ylabel(r"log ([O III]/H$\beta)_B$")
ax.set_xlim(-1,0.5); ax.set_ylim(-1,1.5)

ax = plt.subplot(2,2,4)
im = ax.imshow(mSb, cmap=cmapSb, vmin=1, vmax=3, origin='lower', extent=extent, interpolation='nearest')
cbar = plt.colorbar(im, shrink=1, ticks=[1.33,1.99,2.65])
cbar.ax.set_yticklabels(['SF','LINER','Seyfert'])
plt.plot([0],[0],'+',color='k', markersize=10)
plt.ylabel('$\Delta\delta$ (arcsec)')
plt.xlabel('$\\Delta\\alpha$ (arcsec)')

plt.tight_layout()
plt.savefig("iras_bptb_fixed.png", dpi=200)


# === EW de Hα (narrow e broad) ===
# Tenta ler diretamente do HDU 'EQW_M'; se não existir, estima como fluxo/contínuo próximo de Hα.
try:
    eqw_data = hdul['EQW_M'].data  # (linha, Y, X), normalmente negativo por convenção -> usamos módulo
    idx_ha_n = linhas.index('Ha_6563') if 'Ha_6563' in linhas else None
    idx_ha_b = linhas.index('Ha_6563b') if 'Ha_6563b' in linhas else None
    if idx_ha_n is not None:
        ew_n = np.abs(eqw_data[idx_ha_n, :, :]).astype(float)
    else:
        ew_n = np.full((flux.shape[1], flux.shape[2]), np.nan, dtype=float)
    if idx_ha_b is not None:
        ew_b = np.abs(eqw_data[idx_ha_b, :, :]).astype(float)
    else:
        ew_b = np.full((flux.shape[1], flux.shape[2]), np.nan, dtype=float)
except Exception as _e:
    # Fallback: usa contínuo modelado se disponível para estimar EW ~ Fluxo/Contínuo
    try:
        fitcont = hdul['FITCONT'].data    # (Lambda, Y, X)
        wave = hdul['RESTWAVE'].data      # (Lambda,)
        win = (wave > 6545) & (wave < 6585)
        cont_ha = np.nanmedian(fitcont[win, :, :], axis=0)
        # Usa mapas de fluxo já calculados acima
        ew_n = np.where(cont_ha > 0, f_ha_n / cont_ha, np.nan)
        ew_b = np.where(cont_ha > 0, f_ha_b / cont_ha, np.nan)
    except Exception as _e2:
        # Último recurso: arrays NaN (WHAN ainda é gerado mas sem pontos válidos)
        ew_n = np.full((flux.shape[1], flux.shape[2]), np.nan, dtype=float)
        ew_b = np.full((flux.shape[1], flux.shape[2]), np.nan, dtype=float)
# ===================== WHAN NARROW (estilo pedido) =====================
# Linhas-guia
y0 = np.log10([3, 1000]); x0 = [-0.4, -0.4]   # Star-forming acima de 3 Å, x<-0.4
y1 = np.log10([6, 6]);    x1 = [-0.4, 1]      # sAGN: EW >= 6 Å e x>=-0.4
y2 = np.log10([3, 3]);    x2 = [-0.4, 1]      # wAGN: 3–6 Å e x>=-0.4
y3 = np.log10([3, 3]);    x3 = [-1.5, 1]      # linha de 3 Å
y4 = np.log10([0.5, 0.5]);x4 = [-1.5, 1]      # linha de 0.5 Å

# Razão e EW (linear p/ classificar)
razao_n = np.log10(f_nii_n / f_ha_n)
ew_ha   = ew_n  # linear

# Alocadores
mask    = np.full_like(razao_n, np.nan, dtype=float)
seyfert = np.full_like(razao_n, np.nan, dtype=float)
LINER   = np.full_like(razao_n, np.nan, dtype=float)
retired = np.full_like(razao_n, np.nan, dtype=float)
passive = np.full_like(razao_n, np.nan, dtype=float)
sf      = np.full_like(razao_n, np.nan, dtype=float)

# Classificação (usa EW em Å e x=log([NII]/Ha))
ny, nx = razao_n.shape
for j in range(ny):
    for i in range(nx):
        x = razao_n[j, i]
        ew = ew_ha[j, i]
        if not np.isfinite(x) or not np.isfinite(ew) or ew <= 0:
            continue
        if (ew >= 6.0) and (x > -0.4):
            seyfert[j, i] = ew; mask[j, i] = 5
        elif (ew >= 3.0) and (ew < 6.0) and (x > -0.4):
            LINER[j, i] = ew;   mask[j, i] = 4
        elif (ew >= 3.0) and (x <= -0.4):
            sf[j, i] = ew;      mask[j, i] = 3
        elif (ew < 3.0) and (ew >= 0.5):
            retired[j, i] = ew; mask[j, i] = 2
        elif (ew < 0.5):
            passive[j, i] = ew; mask[j, i] = 1

# Plot
plt.figure(figsize=(9,4))
cmap = ListedColormap(['purple', 'magenta', 'royalblue', 'orange', 'darkred'])
cmap.set_bad(color='white')

plt.subplot(1,2,1)
plt.plot(razao_n, np.log10(seyfert), '.', color='darkred',  ms=0.8)
plt.plot(razao_n, np.log10(LINER),   '.', color='orange',   ms=0.8)
plt.plot(razao_n, np.log10(sf),      '.', color='royalblue',ms=0.8)
plt.plot(razao_n, np.log10(retired), '.', color='magenta',  ms=0.8)
plt.plot(razao_n, np.log10(passive), '.', color='purple',   ms=0.8)

plt.text(-0.8, -0.85,'Passive', color='k')
plt.text(-0.8, -0.05,'Retired', color='k')
plt.text(-0.8,  1.50,'SF',      color='k')
plt.text(-0.15, 0.55,'wAGN',    color='k')
plt.text(-0.15, 1.50,'sAGN',    color='k')

plt.plot(x0, y0, color='k', lw=0.9)
plt.plot(x1, y1, color='k', lw=0.9)
plt.plot(x2, y2, color='k', lw=0.9)
plt.plot(x3, y3, color='k', lw=0.9)
plt.plot(x4, y4, color='k', lw=0.9)

plt.xlabel(r" log ([N II]/H$\alpha)_N$")
plt.ylabel(r" log (EW$_{H\alpha}$)$_N$")
plt.xlim(-1.0, 0.5)
plt.ylim(-1.0, 2.8)

plt.subplot(1,2,2)
plt.imshow(mask, cmap=cmap, vmin=1, vmax=5, interpolation='none',
           origin='lower', extent=extent)
cbar = plt.colorbar(shrink=1, ticks=(1.4, 2.2, 3.0, 3.8, 4.6))
cbar.ax.set_yticklabels(['Passive', 'Retired', 'SF', 'wAGN', 'sAGN'])
plt.plot(0,0, '+k', markersize=7)
plt.ylabel(r'$\Delta\delta$ (arcsec)')
plt.xlabel(r'$\Delta\alpha$ (arcsec)')

plt.tight_layout()
plt.savefig('diagramas_bpt/iras_whann.png', dpi=200)
plt.close()

# ===================== WHAN BROAD (estilo pedido) =====================
# Linhas-guia
y0 = np.log10([3, 1000]); x0 = [-0.4, -0.4]
y1 = np.log10([6, 6]);    x1 = [-0.4, 1]
y2 = np.log10([3, 3]);    x2 = [-0.4, 1]
y3 = np.log10([3, 3]);    x3 = [-1.5, 1]
y4 = np.log10([0.5,0.5]); x4 = [-1.5, 1]

# Razão e EW (linear p/ classificar)
razao_b = np.log10(f_nii_b / f_ha_b)
ew_ha   = ew_b  # linear

# Alocadores
mask    = np.full_like(razao_b, np.nan, dtype=float)
seyfert = np.full_like(razao_b, np.nan, dtype=float)
LINER   = np.full_like(razao_b, np.nan, dtype=float)
retired = np.full_like(razao_b, np.nan, dtype=float)
passive = np.full_like(razao_b, np.nan, dtype=float)
sf      = np.full_like(razao_b, np.nan, dtype=float)

# Classificação
ny, nx = razao_b.shape
for j in range(ny):
    for i in range(nx):
        x = razao_b[j, i]
        ew = ew_ha[j, i]
        if not np.isfinite(x) or not np.isfinite(ew) or ew <= 0:
            continue
        if (ew >= 6.0) and (x > -0.4):
            seyfert[j, i] = ew; mask[j, i] = 5
        elif (ew >= 3.0) and (ew < 6.0) and (x > -0.4):
            LINER[j, i]   = ew; mask[j, i] = 4
        elif (ew >= 3.0) and (x <= -0.4):
            sf[j, i]      = ew; mask[j, i] = 3
        elif (ew < 3.0) and (ew >= 0.5):
            retired[j, i] = ew; mask[j, i] = 2
        elif (ew < 0.5):
            passive[j, i] = ew; mask[j, i] = 1

# Plot
plt.figure(figsize=(9,4))
cmap = ListedColormap(['purple', 'magenta', 'royalblue', 'orange', 'darkred'])
cmap.set_bad(color='white')

plt.subplot(1,2,1)
plt.plot(razao_b, np.log10(seyfert), '.', color='darkred',  ms=0.8)
plt.plot(razao_b, np.log10(LINER),   '.', color='orange',   ms=0.8)
plt.plot(razao_b, np.log10(sf),      '.', color='royalblue',ms=0.8)
plt.plot(razao_b, np.log10(retired), '.', color='magenta',  ms=0.8)
plt.plot(razao_b, np.log10(passive), '.', color='purple',   ms=0.8)

plt.text(-0.8, -0.85,'Passive', color='k')
plt.text(-0.8, -0.05,'Retired', color='k')
plt.text(-0.8,  1.50,'SF',      color='k')
plt.text(-0.15, 0.55,'wAGN',    color='k')
plt.text(-0.15, 1.50,'sAGN',    color='k')

plt.plot(x0, y0, color='k', lw=0.9)
plt.plot(x1, y1, color='k', lw=0.9)
plt.plot(x2, y2, color='k', lw=0.9)
plt.plot(x3, y3, color='k', lw=0.9)
plt.plot(x4, y4, color='k', lw=0.9)

plt.xlabel(r" log ([N II]/H$\alpha)_B$")
plt.ylabel(r" log (EW$_{H\alpha}$)$_B$")
plt.xlim(-1.0, 0.5)
plt.ylim(-1.0, 2.8)

plt.subplot(1,2,2)
plt.imshow(mask, cmap=cmap, vmin=1, vmax=5, interpolation='none',
           origin='lower', extent=extent)
cbar = plt.colorbar(shrink=1, ticks=(1.4, 2.2, 3.0, 3.8, 4.6))
cbar.ax.set_yticklabels(['Passive', 'Retired', 'SF', 'wAGN', 'sAGN'])
plt.plot(0,0, '+k', markersize=7)
plt.ylabel(r'$\Delta\delta$ (arcsec)')
plt.xlabel(r'$\Delta\alpha$ (arcsec)')

plt.tight_layout()
plt.savefig('diagramas_bpt/iras_whanb.png', dpi=200)
plt.close()


'''# === CÁLCULO E PLOTAGEM DA DENSIDADE ELETRÔNICA (SII 6716/6731) ===
import pyneb as pn

# Recuperar mapas de fluxo das linhas [S II] 6716 e 6731 para narrow e broad
f_sii_n = bpt_flux_maps['narrow'].get('SII_6716', np.full((ny, nx), np.nan))
f_sii_n31 = bpt_flux_maps['narrow'].get('SII_6731', np.full((ny, nx), np.nan))

f_sii_b = bpt_flux_maps['broad'].get('SII_6716', np.full((ny, nx), np.nan))
f_sii_b31 = bpt_flux_maps['broad'].get('SII_6731', np.full((ny, nx), np.nan))

# Calcular razão SII 6716 / 6731
s2_ratio_n = f_sii_n / f_sii_n31
s2_ratio_b = f_sii_b / f_sii_b31

# Criar objeto PyNeb
S2 = pn.Atom('S', 2)

# Calcular densidade eletrônica para T = 10^4 K
# pyneb pode não estar instalado, vou deixar o bloco como comentário
# den_n = S2.getTemDen(s2_ratio_n, tem=1e4, wave1=6716, wave2=6731)
# den_b = S2.getTemDen(s2_ratio_b, tem=1e4, wave1=6716, wave2=6731)

# Plotar os mapas
plt.figure(figsize=(10, 4))

# Narrow
plt.subplot(1, 2, 1)
plt.title(r'n$_{e \ N}$')
# den_n = ... (se o pyneb estivesse instalado e den_n calculado)
# Vamos criar um array de teste para o exemplo de contour
# den_n_test = np.random.rand(ny, nx) * 1000 + 50 
# np.copyto(den_n_test, den_n, where=np.isfinite(den_n)) # Usar o real se existir

# Usando s2_ratio_n como substituto de exemplo para a imagem (se den_n não for calculado)
data_to_plot_n = s2_ratio_n
vmin, vmax = np.nanpercentile(data_to_plot_n, [5, 95])
cf = np.linspace(vmin, vmax, num=5)

plt.imshow(data_to_plot_n, cmap='plasma', origin='lower', extent=extent, vmin=vmin, vmax=vmax)
plt.contour(data_to_plot_n, levels=5, colors='white', origin='lower', extent=extent, linewidths=0.5)

plt.colorbar(shrink=1, ticks=cf)
plt.plot(0, 0, '+', color='k', markersize=7)
plt.ylabel('$\Delta$Y (arcsec)')
plt.xlabel('$\Delta$X (arcsec)')

# Broad
plt.subplot(1, 2, 2)
plt.title(r'n$_{e \ B}$')
# den_b = ... (se o pyneb estivesse instalado e den_b calculado)
data_to_plot_b = s2_ratio_b
vmin, vmax = np.nanpercentile(data_to_plot_b, [5, 95])
cf = np.linspace(vmin, vmax, num=5)

plt.imshow(data_to_plot_b, cmap='plasma', origin='lower', extent=extent, vmin=vmin, vmax=vmax)
plt.contour(data_to_plot_b, levels=5, colors='white', origin='lower', extent=extent, linewidths=0.5)

plt.colorbar(shrink=1, ticks=cf)
plt.plot(0, 0, '+', color='k', markersize=7)
plt.xlabel('$\Delta$X (arcsec)')

plt.tight_layout()
plt.savefig('diagramas_bpt/densidade_eletronica.png')
'''
plt.close()

print("Salvo: iras_bptn_fixed.png, iras_bptb_fixed.png, diagramas_bpt/densidade_eletronica.png")
print(f"Centro calculado da imagem (coordenadas de pixel): xc={xc:.2f}, yc={yc:.2f}")
