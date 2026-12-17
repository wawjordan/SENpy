from pathlib import Path
from itertools import product
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import common_utils as util
from plotting_core import data_channel, line_styler, plot_lines, lines, markers, default_colors

force_key = { 
  "x"   : "Cx",
  "y"   : "Cy",
  "z"   : "Cz",
  "xp"  : "Cx_p",
  "yp"  : "Cy_p",
  "zp"  : "Cz_p",
  "xv"  : "Cx_v",
  "yv"  : "Cy_v",
  "zv"  : "Cz_v",
  "xi0" : "Axial(imin) - (N)",
  "xi1" : "Axial(imax) - (N)",
  "xj0" : "Axial(jmin) - (N)",
  "xj1" : "Axial(jmax) - (N)",
  "xk0" : "Axial(kmin) - (N)",
  "xk1" : "Axial(kmax) - (N)",
  "yi0" : "Normal(imin) - (N)",
  "yi1" : "Normal(imax) - (N)",
  "yj0" : "Normal(jmin) - (N)",
  "yj1" : "Normal(jmax) - (N)",
  "yk0" : "Normal(kmin) - (N)",
  "yk1" : "Normal(kmax) - (N)",
  "zi0" : "Lateral(imin) - (N)",
  "zi1" : "Lateral(imax) - (N)",
  "zj0" : "Lateral(jmin) - (N)",
  "zj1" : "Lateral(jmax) - (N)",
  "zk0" : "Lateral(kmin) - (N)",
  "zk1" : "Lateral(kmax) - (N)",
}
force_var_text = {
  "Cx"   : r"$C_x$",
  "Cy"   : r"$C_y$",
  "Cz"   : r"$C_z$",
  "Cx_p" : r"$C_{x_p}$",
  "Cy_p" : r"$C_{y_p}$",
  "Cz_p" : r"$C_{z_p}$",
  "Cx_v" : r"$C_{x_v}$",
  "Cy_v" : r"$C_{y_v}$",
  "Cz_v" : r"$C_{z_v}$",
  "Axial(imin) - (N)" : r"$C_{x_{i_{min}}}$",
  "Axial(imax) - (N)" : r"$C_{x_{i_{max}}}$",
  "Axial(jmin) - (N)" : r"$C_{x_{j_{min}}}$",
  "Axial(jmax) - (N)" : r"$C_{x_{j_{max}}}$",
  "Axial(kmin) - (N)" : r"$C_{x_{k_{min}}}$",
  "Axial(kmax) - (N)" : r"$C_{x_{k_{max}}}$",
  "Axial(imin) - (N)" : r"$C_{x_{i_{min}}}$",
  "Normal(imax) - (N)" : r"$C_{y_{i_{max}}}$",
  "Normal(jmin) - (N)" : r"$C_{y_{j_{min}}}$",
  "Normal(jmax) - (N)" : r"$C_{y_{j_{max}}}$",
  "Normal(kmin) - (N)" : r"$C_{y_{k_{min}}}$",
  "Normal(kmax) - (N)" : r"$C_{y_{k_{max}}}$",
  "Normal(imax) - (N)" : r"$C_{y_{i_{max}}}$",
  "Lateral(imin) - (N)" : r"$C_{z_{i_{min}}}$",
  "Lateral(imax) - (N)" : r"$C_{z_{i_{max}}}$",
  "Lateral(jmin) - (N)" : r"$C_{z_{j_{min}}}$",
  "Lateral(jmax) - (N)" : r"$C_{z_{j_{max}}}$",
  "Lateral(kmin) - (N)" : r"$C_{z_{k_{min}}}$",
  "Lateral(kmax) - (N)" : r"$C_{z_{k_{max}}}$",
}
force_type_info = {
  "Primal_forces"                  : ["primal error",force_var_text],
  "Primal_reconstructed_forces"    : ["primal error (rec.)",force_var_text],
  "Corrected_forces"               : ["corr. error",force_var_text],
  "Corrected_reconstructed_forces" : ["corr. error (rec.)",force_var_text],
  "Exact_forces"                   : ["exact error",force_var_text],
  "Exact_reconstructed_forces"     : ["exact error (rec.)",force_var_text],
}
prim_var_text = {
  0 : r"$\rho$",
  1 : r"$u$",
  2 : r"$v$",
  3 : r"$w$",
  4 : r"$P$",
  5 : r"$\tilde{\nu}$",
}
cons_var_text = {
  0 : r"$\rho$",
  1 : r"$\rho u$",
  2 : r"$\rho v$",
  3 : r"$\rho w$",
  4 : r"$\rho e$",
  5 : r"$\rho \tilde{\nu}$",
}
type_info = {
  "Reconstruction_error"           : ["rec. error",prim_var_text],
  "TE_exact"                       : ["TE (exact)",cons_var_text],
  "TE_estimated"                   : ["TE (est.)",cons_var_text],
  "TE_error"                       : ["TE (error)",cons_var_text],
  "DE_primal_primitive"            : ["primal DE",prim_var_text],
  "DE_primal_primitive_flagged"    : ["primal DE (flagged)",prim_var_text],
  "DE_primal_conserved"            : ["primal DE",cons_var_text],
  "DE_primal_conserved_flagged"    : ["primal DE (flagged)",cons_var_text],
  "DE_corrected_primitive"         : ["corr. DE",prim_var_text],
  "DE_corrected_primitive_flagged" : ["corr. DE (flagged)",prim_var_text],
  "DE_corrected_conserved"         : ["corr. DE",cons_var_text],
  "DE_corrected_conserved_flagged" : ["corr. DE (flagged)",cons_var_text],
}
norm_text = { 
  0 : "Norm: $L_{1}$",
  1 : "Norm: $L_{2}$",
  2 : "Norm: $L_{\infty}$",
}

var_map = {
  "rho":0,
  "u"  :1,
  "v"  :2,
  "w"  :3,
  "p"  :4,
}
norm_map = {
  "L1"  :0,
  "L2"  :1,
  "Linf":2,
}

def get_error_subset( DE_dict,
                      keys=[],
                      cases=[],
                      levels=[],
                      vars=[],
                      norms=[],
                      iters=[],
                      layers=[],):

  if not isinstance(keys,(list,tuple)):   keys   = [keys]
  if not isinstance(cases,(list,tuple)):  cases  = [cases]
  if not isinstance(levels,(list,tuple)): levels = [levels]
  if not isinstance(vars,(list,tuple)):   vars   = [vars]
  if not isinstance(norms,(list,tuple)):  norms  = [norms]
  if not isinstance(iters,(list,tuple)):  iters  = [iters]
  if not isinstance(layers,(list,tuple)): layers = [layers]
  
  if len(keys)==0:
    keys = [key for key in type_info]
  if not isinstance(keys,(list,tuple)):
    keys = [keys]

  arrays = [DE_dict[key] for key in type_info]
  max_shape = np.max([arr.shape for arr in arrays], axis=0)
  arrays = [DE_dict[key] for key in keys]
  # loop through and find anything that needs to be padded
  padded_arrays = []
  for arr in arrays:
    pad_width = [(0, max_shape[i] - arr.shape[i]) for i in range(len(max_shape))]
    padded_arr = np.pad(arr, pad_width, mode='constant', constant_values=np.NaN)
    padded_arrays.append(padded_arr)
  full = np.stack(padded_arrays,axis=0)

  keys = np.arange(np.size(full,axis=0))
  if len(cases)==0:
    cases  = np.arange(np.size(full,axis=1))
  else:
    cases = np.asarray(cases).reshape(-1)
  if len(levels)==0:
    levels = np.arange(np.size(full,axis=2))
  else:
    levels = np.asarray(levels).reshape(-1)
  if len(vars)==0:
    vars   = np.arange(np.size(full,axis=3))
  else:
    vars = np.asarray(vars).reshape(-1)
  if len(norms)==0:
    norms  = np.arange(np.size(full,axis=4))
  else:
    norms = np.asarray(norms).reshape(-1)
  if len(iters)==0:
    iters  = np.arange(np.size(full,axis=5))
  else:
    iters = np.asarray(iters).reshape(-1)
  if len(layers)==0:
    layers = np.arange(1)
  else:
    layers = np.asarray(layers).reshape(-1)

  grid = np.ix_(keys,cases,levels,vars,norms,iters,layers)
  out = full[grid]
  return out

def calc_OOA( DE_slice, r=2):
  DE = DE_slice.flatten()
  OOA = np.full_like(DE, np.nan)
  with np.errstate(invalid='ignore', divide='ignore'): # suppress NaN warnings for this calc
    for i in range(1, len(DE)):
      OOA[i] = np.log( DE[i-1] / DE[i] ) / np.log(r)
      OOA[i] = np.nan_to_num( OOA[i], nan=np.nan, posinf=np.nan, neginf=np.nan)
  return OOA

if __name__ == "__main__":
  plt.style.use('matlab.mplstyle')
  # plt.style.use('interactive.mplstyle')
  filename ='/mnt/c/Users/Will/Downloads/error_norms_parabola_curv.h5'
  DE_dict = util.read_hdf5_dict(filename)
  KEYS  = ["DE_corrected_primitive"]
  CASES = [0,2,4,6,8]
  # VARS  = ["rho", "u", "v", "p"]
  VARS  = ["u"]
  NORMS = ["L2"]
  ITERS = [0,20]
  LAYERS = [0]
  
  DE = get_error_subset(DE_dict,
                        keys=KEYS,
                        cases=CASES,
                        vars=[var_map[v] for v in VARS],
                        norms=[norm_map[n] for n in NORMS],
                        iters=ITERS,
                        layers=LAYERS,)
  km = {k:i for i,k in enumerate(KEYS)}
  cm = {c:i for i,c in enumerate(CASES)}
  vm = {v:i for i,v in enumerate(VARS)}
  nm = {n:i for i,n in enumerate(NORMS)}
  im = {iter:i for i,iter in enumerate(ITERS)}
  lm = {layer:l for l,layer in enumerate(LAYERS)}
  h = np.sqrt(DE_dict["N1"])
  cases_ERR = [{"values": {"type":     k,
                           "case":     c,
                           "variable": v,
                           "norm":     n,
                           "iter":     i,
                           "layer":    l,},
                "x": h,
                "y": DE[km[k],cm[c],:,vm[v],nm[n],im[i],lm[l]]}
            for k, c, v, n, i, l in product( KEYS, CASES, VARS, NORMS, ITERS, LAYERS)]

  cases_OOA = [{"values": {"type":     k,
                           "case":     c,
                           "variable": v,
                           "norm":     n,
                           "iter":     i,
                           "layer":    l,},
                "x": h,
                "y": calc_OOA( DE[km[k],cm[c],:,vm[v],nm[n],im[i],lm[l]] )}
              for k, c, v, n, i, l in product( KEYS, CASES, VARS, NORMS, ITERS, LAYERS)]

  channels = []
  
  # channels.append( data_channel("variable",
  #                                 ["marker",'color'],
  #                                 dict( zip(VARS,zip(markers,default_colors))),
  #                                 title="" ))
  channels.append( data_channel("case",
                                "marker",
                                dict( zip(CASES,markers)),
                                title="" ))
  channels.append( data_channel("variable",
                                    "color",
                                    dict( zip(VARS,default_colors)),
                                    title="" ))
  channels.append( data_channel("iter",
                                  "linestyle",
                                  dict( zip(ITERS,lines.values()) ),
                                  title="iteration",) )

  base_args = dict( linewidth=2,
                    markersize=8,
                    markevery=1, )
  highlight_args = dict( linewidth=3,
                    markersize=15, )
  muted_args     = dict( alpha=0.5 )
  styler = line_styler( channels=channels,
                        base_args=base_args,
                        highlight_args=highlight_args,
                        muted_args=muted_args,
                      )

  highlight_case = {} #{"variable": "rho", "norm": "L2", "iter": 200}

  
  fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(7.5, 5.5))
  start_order = -1
  end_order   = 5
  
  plot_lines(axs[0], cases_ERR, styler, highlight=highlight_case)
  axs[0].set(xscale="log", yscale="log", xlabel="$(N_{cells})^{1/2}$", ylabel="Error Norm")
  bbox = axs[0].dataLim
  start_exp = np.floor(np.log10(bbox.ymin))
  end_exp   = np.ceil(np.log10(bbox.ymax))
  ylimits = 10.**np.array([start_exp,end_exp])
  axs[0].set_ylim(ylimits)
  axs[0].set_xlim(10,1000)
  axs[0].minorticks_on()
  axs[0].grid(True,which='both')
  axs[0].yaxis.set_minor_formatter(ticker.NullFormatter())
  axs[0].yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.linspace(0.,1.,11), numticks=1000))
  axs[0].yaxis.set_major_locator(ticker.LogLocator(base=10.0, subs=(1.,), numticks=1000))

  plot_lines(axs[1], cases_OOA, styler, highlight=highlight_case)
  axs[1].set(xscale="log", yscale="linear", xlabel="$(N_{cells})^{1/2}$", ylabel="Observed Order of Accuracy")
  axs[1].set_ylim(start_order,end_order)
  axs[1].set_xlim(10,1000)
  axs[1].minorticks_on()
  axs[1].grid(True,which='both')
  axs[1].yaxis.set_minor_formatter(ticker.NullFormatter())
  axs[1].set_yticks(np.linspace(start_order,end_order,2*(end_order-start_order)+1), minor=True)

  leg = styler.add_channel_legend(axs[0], "case", "lower left")
  [x0,y0,width,height] = leg.get_window_extent().transformed(axs[0].transAxes.inverted()).bounds
  leg = styler.add_channel_legend(axs[0], "variable", "lower left",bbox_to_anchor=(x0+width,y0))
  [x0,y0,width,height] = leg.get_window_extent().transformed(axs[0].transAxes.inverted()).bounds
  leg = styler.add_channel_legend(axs[0], "iter",       "lower left", bbox_to_anchor=(x0+width,y0))  
  
  
  plt.show(block=False)
  
  dumb = 1