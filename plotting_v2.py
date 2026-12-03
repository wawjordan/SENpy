from pathlib import Path
import itertools
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
# from sys import stderr, stdout
# import zipfile
# import warnings
# import pdb
# import re
# import h5py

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
colors = ["#1171BE","#DD5400","#EDB120","#8516D1","#3BAA32","#2FBEEF","#D1048B"]
markers = ['o', 's', 'd', '^', 'v', '<', '>', '1', '2', '3', '4', 'p', '*', 'h', '+', 'x']
lines   = ['-','--','-.',':']
cycle_dict = {
  "color"     : colors,
  "linestyle" : lines,
  "marker"    : markers,
  "null"      : [None]
}

def read_hdf5_dict(filename):
  import h5py
  with h5py.File(Path(filename).resolve(), 'r') as f:
    dic = h5_to_dict(f)
  return dic


def h5_to_dict(h5_object):
  import h5py
  """
  Recursively converts an h5py File or Group into a Python dictionary.
  """
  dic = {}
  for key, item in reversed(h5_object.items()):
    if isinstance(item, h5py.Dataset):
      # Load dataset as a NumPy array
      dic[key] = item[:]  # or item[:]
    elif isinstance(item, h5py.Group):
      # Recursively read the subgroup
      dic[key] = h5_to_dict(item)
  return dic


def plot_error_vs_iter( DE_slice: np.ndarray,
                        ax=None,
                        **kwargs):
  # iter: iterative correction number
  # DE_slice: slice of ndarray
  # ax: axes object
  if ax is None:
    ax = plt.gca()
  DE = DE_slice.flatten()
  DE[DE==0] = np.nan
  ax.plot( np.arange(len(DE)), DE, **kwargs)
  return ax

# def plot_error_vs_N_vs_iter( N  : np.ndarray,
#                              DE_slice: np.ndarray,
#                              n_iter,
#                              ndim=None,
#                              ax=None,
#                              **kwargs):
#   # iter: iterative correction number
#   # DE_slice: slice of ndarray
#   # ax: axes object
#   if ax is None:
#     ax = plt.gca()
#   DE = DE_slice.squeeze()
#   DE[DE==0] = np.nan
#   if ndim is None:
#     nn = N.flatten()
#   else:
#     nn = N.flatten()**(1./ndim)
#   ax.contourf( nn, np.arange(n_iter), DE, **kwargs)
#   return ax

def preplot_from_param_refine_DE_dict( DE_dict,
                                       DE_key=None,
                                       cases=None,
                                       levels=None,
                                       vars=0,
                                       norms=0,
                                       layers=0,):
  # preprocessing arguments for plotting force errors
  if DE_key is None:
    DE_key_ = ['DE_primal_primitive']
  else:
    DE_key_ = DE_key if isinstance(DE_key, list) else [DE_key]

  # counting
    n_cases  = DE_dict[DE_key_[0]].shape[0]
    n_levels = DE_dict[DE_key_[0]].shape[1]
    n_iters = 1
    for key in DE_key_:
      n_iters = max( n_iters, DE_dict[key].shape[4] )
  
    # clean up inputs
    if cases is None:
      cases_ = np.arange(n_cases)
    else:
      cases_ = cases if isinstance(cases, list) else [cases]
  
    if levels is None:
      levels_ = np.arange(n_levels)
    else:
      levels_ = levels if isinstance(levels, list) else [levels]
    
    vars_   = vars if isinstance(vars, list) else [vars]
    norms_  = norms if isinstance(norms, list) else [norms]
    layers_ = layers if isinstance(layers, list) else [layers]

  return DE_key_, cases_, levels_, vars_, norms_, layers_, n_iters

def preplot_from_param_refine_F_dict( F_dict,
                                      F_key=None,
                                      cases=None,
                                      levels=None,
                                      vars=0,):
  # preprocessing arguments for plotting force errors
  if F_key is None:
    F_key_ = ['Primal_forces']
  else:
    F_key_ = F_key if isinstance(F_key, list) else [F_key]

  # counting
  key_ = next(iter(F_dict['Exact_forces']))
  var  = next(iter(F_dict['Exact_forces'][key_]))
  n_cases  = F_dict[F_key_[0]][key_][var].shape[0]
  n_levels = F_dict[F_key_[0]][key_][var].shape[1]
  n_iters = 1
  for key in F_key_:
    for key_ in F_dict[key]:
      for var in F_dict[key][key_]:
        n_iters = max( n_iters, F_dict[key][key_][var].shape[2] )

  # clean up inputs
  if cases is None:
    cases_ = np.arange(n_cases)
  else:
    cases_ = cases if isinstance(cases, list) else [cases]

  if levels is None:
    levels_ = np.arange(n_levels)
  else:
    levels_ = levels if isinstance(levels, list) else [levels]
  
  vars_   = vars if isinstance(vars, list) else [vars]

  return F_key_, cases_, levels_, vars_, n_iters

def collect_legend_info(DE_key,
                        cases,
                        levels,
                        vars,
                        norms,
                        layers,
                        mapping_dict):
  # mapping_dict : provides a map for [colors/lines/markers] to data
  # Example:
  # mapping_dict  = { "group" : "color",
  #                   "case"  : "marker",
  #                   "level" : "null",
  #                   "var"   : "null",
  #                   "norm"  : "linestyle",
  #                   "layer" : "null",
  #                 }

  # invert the mapping_dict
  # this takes a line style and outputs a the dimension it maps to
  style_dict = { key: None for key in cycle_dict }
  for key, value in mapping_dict.items():
    style_dict[value] = key

  # copy mapping_dict to be container for the cycle components
  map_dict = mapping_dict.copy()
  
  labels    = []
  cyc1 = itertools.cycle(cycle_dict[mapping_dict["group"]])
  for j,key in enumerate(DE_key): # group loop
    map_dict["group"] = next(cyc1)
    cyc2 = itertools.cycle(cycle_dict[mapping_dict["case"]])
    for case_num, _ in enumerate(cases): # case loop
      map_dict["case"] = next(cyc2)
      cyc3 = itertools.cycle(cycle_dict[mapping_dict["level"]])
      for level in levels: # level loop
        map_dict["level"] = next(cyc3)
        cyc4 = itertools.cycle(cycle_dict[mapping_dict["var"]])
        for var in vars: # var loop
          map_dict["var"] = next(cyc4)
          cyc5 = itertools.cycle(cycle_dict[mapping_dict["norm"]])
          for norm in norms: # norm loop
            map_dict["norm"] = next(cyc5)
            cyc6 = itertools.cycle(cycle_dict[mapping_dict["layer"]])
            for layer in layers: # layer loop
              map_dict["layer"] = next(cyc6)
              labels.append({ "key_name"   : key,
                              "case_num"   : case_num,
                              "type_name"  : type_info[key][0],
                              "var_name"   : type_info[key][1][var],
                              "norm_name"  : norm_text[norm],
                              "layer_num"  : layer,
                              "color"      :'k'  if style_dict["color"]     is None else map_dict[style_dict["color"]],
                              "marker"     : ''  if style_dict["marker"]    is None else map_dict[style_dict["marker"]],
                              "line_style" : '-' if style_dict["linestyle"] is None else map_dict[style_dict["linestyle"]],
                            } )
  lbls = []
  if mapping_dict["group"] != "null" and len(DE_key)>1:
    cyc1 = itertools.cycle(cycle_dict[mapping_dict["group"]])
    for key in DE_key: # group loop
      lbls.append({type_info[key][0] : {mapping_dict["group"]:next(cyc1)} })
  if mapping_dict["case"] != "null" and len(cases)>1:
    cyc2 = itertools.cycle(cycle_dict[mapping_dict["case"]])
    for case_num in cases: # case loop
      lbls.append({f"case {case_num}" : {mapping_dict["case"]:next(cyc2)} })
  if mapping_dict["level"] != "null" and len(levels)>1:
    cyc3 = itertools.cycle(cycle_dict[mapping_dict["level"]])
    for level in levels: # level loop
      lbls.append({f" {level}" : {mapping_dict["level"]:next(cyc3)} })
  if mapping_dict["var"] !="null":
    unique_vars = list(dict.fromkeys(d["var_name"] for d in labels if "var_name" in d))
    if len(unique_vars)>1:
      cyc4 = itertools.cycle(cycle_dict[mapping_dict["var"]])
      for i, var in enumerate(vars): # var loop
        lbls.append({unique_vars[i] : {mapping_dict["var"]:next(cyc4)} })
  if mapping_dict["norm"] !="null" and len(norms)>1:
    cyc5 = itertools.cycle(cycle_dict[mapping_dict["norm"]])
    for norm in norms: # norm loop
      lbls.append({norm_text[norm] : {mapping_dict["norm"]:next(cyc5)} })
  if mapping_dict["layer"] !="null" and len(layers)>1:
    cyc6 = itertools.cycle(cycle_dict[mapping_dict["layer"]])
    for layer in layers: # layer loop
      lbls.append({f"layer {layer}" : {mapping_dict["layer"]:next(cyc6)} })
  return labels, lbls

def collect_legend_info_forces( F_key,
                                cases,
                                levels,
                                vars,
                                mapping_dict):
  from copy import deepcopy
  # mapping_dict : provides a map for [colors/lines/markers] to data
  # Example:
  # mapping_dict  = { "group" : "color",
  #                   "case"  : "marker",
  #                   "var"   : "null",
  #                   "level" : "linestyle"
  #                 }
  # first check if mapping dict has overrides
  cyc_dict = deepcopy(cycle_dict)

  # copy mapping_dict to be container for the cycle components
  map_dict = deepcopy(mapping_dict)

  # invert the mapping_dict
  style_dict = { key: None for key in cycle_dict }
  for key, value in mapping_dict.items():
    if isinstance(value,tuple):
      cyc_dict[value[0]][:0] = value[1] # prepend custom data
      style_dict[value[0]] = key
      map_dict[key] = value[0]
    else:
      style_dict[value] = key

  # copy back
  mapping_dict = deepcopy(map_dict)
  
  labels    = []
  cyc1 = itertools.cycle(cyc_dict[mapping_dict["group"]])
  for key in F_key: # group loop
    map_dict["group"] = next(cyc1)
    cyc2 = itertools.cycle(cyc_dict[mapping_dict["case"]])
    for case_num, _ in enumerate(cases): # case loop
      map_dict["case"] = next(cyc2)
      cyc3 = itertools.cycle(cyc_dict[mapping_dict["level"]])
      for level in levels: # level loop
        map_dict["level"] = next(cyc3)
        cyc4 = itertools.cycle(cyc_dict[mapping_dict["var"]])
        for var in vars: # var loop
          map_dict["var"] = next(cyc4)
          labels.append({ "key_name"   : key,
                          "case_num"   : case_num,
                          "level_num"  : level,
                          "type_name"  : force_type_info[key][0],
                          "var_name"   : force_type_info[key][1][force_key[var]],
                          "color"      : 'k' if style_dict["color"]     is None else map_dict[style_dict["color"]],
                          "marker"     : ''  if style_dict["marker"]    is None else map_dict[style_dict["marker"]],
                          "line_style" : '-' if style_dict["linestyle"] is None else map_dict[style_dict["linestyle"]],
                        } )
  lbls = []
  if mapping_dict["group"] != "null" and len(F_key)>1:
    cyc1 = itertools.cycle(cyc_dict[mapping_dict["group"]])
    for key in F_key: # group loop
      lbls.append({force_type_info[key][0] : {mapping_dict["group"]:next(cyc1)} })
  if mapping_dict["case"] != "null" and len(cases)>1:
    cyc2 = itertools.cycle(cyc_dict[mapping_dict["case"]])
    for case_num in cases: # case loop
      lbls.append({f"case {case_num}" : {mapping_dict["case"]:next(cyc2)} })
  if mapping_dict["level"] != "null" and len(levels)>1:
    cyc3 = itertools.cycle(cyc_dict[mapping_dict["level"]])
    for level in levels: # level loop
      lbls.append({f" {level}" : {mapping_dict["level"]:next(cyc3)} })
  if mapping_dict["var"] !="null":
    unique_vars = list(dict.fromkeys(d["var_name"] for d in labels if "var_name" in d))
    if len(unique_vars)>1:
      cyc4 = itertools.cycle(cyc_dict[mapping_dict["var"]])
      for i, var in enumerate(vars): # var loop
        lbls.append({unique_vars[i] : {mapping_dict["var"]:next(cyc4)} })
  return labels, lbls

def plot_ERR_from_param_refine_dict(DE_dict,
                                    mapping_dict,
                                    DE_key=None,
                                    cases=None,
                                    levels=None,
                                    vars=0,
                                    norms=0,
                                    layers=0,
                                    ax=None,
                                    **kwargs):
  # DE_dict: dictionary from the function 'parametric_refinement_error_norms'
  # mapping_dict: dictionary that specifies what linestyle element applies to which variables
  # DE_key: which field in DE_dict will be plotted (defaults to 'DE_primal_primitive')
  # cases: which cases to plot (default to all)
  # levels: which grid levels to plot (default to all)
  # vars: which variables to plot (default to all)
  # norms: which norms to plot (default to 1)
  # layers: which number of excluded layers (default to no excluded layers)
  # ax: axes object
  DE_key_, cases_, levels_, vars_, norms_, layers_, n_iters = preplot_from_param_refine_DE_dict( 
                             DE_dict,
                             DE_key=DE_key,
                             cases=cases,
                             levels=levels,
                             vars=vars,
                             norms=norms,
                             layers=layers)
  labels, lbls = collect_legend_info( DE_key_,
                                      cases_,
                                      levels_,
                                      vars_,
                                      norms_,
                                      layers_,
                                      mapping_dict )
  DE = [np.array(DE_dict[key]) for key in DE_key_]
  N  = np.array(DE_dict['N1'])
  cnt = -1
  for de in DE:
    for case in cases_:
      for level in levels_:
        for var in vars_:
          for norm in norms_:
            for layer in layers_:
              cnt += 1
              ax = plot_error_vs_iter(de[case,level,var,norm,:,layer].squeeze(),
                                      ax=ax, 
                                      color=labels[cnt]["color"], 
                                      marker=labels[cnt]["marker"], 
                                      linestyle=labels[cnt]["line_style"],
                                      **kwargs )
  if len(norms)==1:
      ax.text(0.05, 0.95, labels[0]["norm_name"], transform=ax.transAxes, fontsize=12,
                                                  verticalalignment='top')
  
  for lbl in lbls:
    for key, value in lbl.items():
      if len(norms)==1 and 'Norm' in key:
        continue
      if "color" in value:
        ax.plot( np.nan, np.nan, label=key, **value, **kwargs)
      else:
        ax.plot( np.nan, np.nan, color="black", label=key, **value, **kwargs)
  ax.set_axisbelow(True)
  ax.grid(True, which='both', axis='both')
  ax.grid(which='major', linestyle='-', linewidth=0.8, color='black')
  ax.grid(which='minor', linestyle=':', linewidth=0.5, color='gray')
  ax.set_axisbelow(True)
  ax.grid(True, which='both', axis='both')
  ax.grid(which='major', linestyle='-', linewidth=0.8, color='black')
  ax.grid(which='minor', linestyle=':', linewidth=0.5, color='gray')
  ax.set_xlabel('Iteration')
  ax.set_ylabel('Error Norm')
  ax.set_yscale('log')
  return ax, labels

def plot_force_ERR_from_param_refine_dict(F_dict,
                                          mapping_dict,
                                          F_key=None,
                                          cases=None,
                                          levels=None,
                                          vars=0,
                                          ax=None,
                                          **kwargs):
  # F_dict: dictionary from the function 'parametric_refinement_force_errors'
  # mapping_dict: dictionary that specifies what linestyle element applies to which variables
  # F_key: which field in F_dict will be plotted (defaults to 'Primal_forces')
  # ndim: number of spatial dimensions for the simulation
  # cases: which cases to plot (default to all)
  # levels: which grid levels to plot (default to all)
  # vars: which variables to plot (default to all)
  # iters: which iterative corrections to plot (default to last)
  # n_dim: number of spatial dimensions for the simulation
  # r: refinement factor; assumed as 2 unless specified
  # ax: axes object
  F_key_, cases_, levels_, vars_, n_iters = preplot_from_param_refine_F_dict( 
                             F_dict,F_key=F_key,cases=cases, levels=levels, vars=vars )
  labels, lbls = collect_legend_info_forces( F_key_, cases_, levels_, vars_, mapping_dict )
  # Only single block right now
  DE = [F_dict[key]['blck 001'] for key in F_key_]
  N  = np.array(F_dict['N1'])
  cnt = -1
  for de in DE:
    for case in cases_:
      for level in levels_:
        for var in vars_:
          cnt += 1
          ax = plot_error_vs_iter(de[force_key[var]][case,level,:].squeeze(),
                                  ax=ax, 
                                  color=labels[cnt]["color"], 
                                  marker=labels[cnt]["marker"], 
                                  linestyle=labels[cnt]["line_style"],
                                  **kwargs )
  
  for lbl in lbls:
    for key, value in lbl.items():
      if "color" in value:
        ax.plot( np.nan, np.nan, label=key, **value, **kwargs)
      else:
        ax.plot( np.nan, np.nan, color="black", label=key, **value, **kwargs)
  ax.set_axisbelow(True)
  ax.grid(True, which='both', axis='both')
  ax.grid(which='major', linestyle='-', linewidth=0.8, color='black')
  ax.grid(which='minor', linestyle=':', linewidth=0.5, color='gray')
  ax.set_xlabel('Iteration')
  ax.set_ylabel('Error')
  ax.set_yscale('log')
  return ax, labels

if __name__ == "__main__":
  # combinations = list(itertools.product(*[markers,colors]))
  plt.rcParams['font.size'] = 16
  # plt.rcParams["lines.markersize"] = 10
  # plt.rcParams['lines.markeredgewidth'] = 2.5
  plt.rcParams['lines.linewidth'] = 2
  # filename ='/mnt/c/Users/wajordan/Downloads/test_force_errors.h5'
  # filename ='/mnt/c/Users/Will/Downloads/force_errors_ringleb_1.h5'
  filename ='/mnt/c/Users/Will/Downloads/force_errors_airfoil_3.h5'
  F_dict = read_hdf5_dict(filename)
  F_key = ['Primal_forces','Corrected_reconstructed_forces']
#   # sel: MMS | Slip
#   #  1 :  F  |  F
#   #  2 :  F  |  T
#   #  3 :  T  |  F
#   #  4 :  T  |  T
  # sel = 2
  # cases  = list(np.array([0,4,8])+sel-1)
  cases  = [32,33,34,35]
  vars   = ["x"]
  levels = [1,2,3,4]
  markersize = 8
  fillstyle='none'
  mapping_dict  = {
    "group" : ("marker",['+','']),
    "case"  : "color",
    "var"   : "null",
    "level" : "linestyle",
  }
  fig, axs = plt.subplots(nrows=1, ncols=1, figsize=(7.5, 5.5))

  axs, labels = plot_force_ERR_from_param_refine_dict( F_dict,
                                            mapping_dict,
                                            F_key=F_key,
                                            cases=cases,
                                            levels=levels,
                                            vars=vars,
                                            markersize=markersize,
                                            fillstyle=fillstyle,
                                            ax=axs )
  bbox = axs.dataLim
  start_exp = np.floor(np.log10(bbox.ymin))-2
  end_exp   = np.ceil(np.log10(bbox.ymax))
  ylimits = 10.**np.array([start_exp,end_exp])
  axs.set_ylim(ylimits)
  axs.yaxis.set_minor_formatter(ticker.NullFormatter())
  axs.yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.linspace(0.,1.,11), numticks=1000))
  axs.yaxis.set_major_locator(ticker.LogLocator(base=10.0, subs=(1.,), numticks=1000))
  axs.legend(ncols=3,loc='lower left',framealpha=1.0)
  plt.show(block=False)
  dumb = 1

# if __name__ == "__main__":
#   plt.rcParams['font.size'] = 16
#   plt.rcParams["lines.markersize"] = 10
#   plt.rcParams['lines.markeredgewidth'] = 2.5
#   plt.rcParams['lines.linewidth'] = 3
#   # filename ='/mnt/c/Users/wajordan/Downloads/test.h5'
#   # filename ='/mnt/c/Users/Will/Downloads/error_norms_ringleb_1.h5'
#   # filename ='/mnt/c/Users/Will/Downloads/error_norms_airfoil.h5'
#   filename ='/mnt/c/Users/Will/Downloads/error_norms.h5'
#   DE_dict = read_hdf5_dict(filename)
#   DE_key = ['DE_corrected_primitive']
#   # DE_key = ['DE_corrected_primitive']
#   # cases  = [1,5,9,13]
#   # cases  = [3,7,11,15]
#   # cases  = [0,4,8]
#   # cases  = [i for i in range(8)]
#   # sel: MMS | Slip
#   #  1 :  F  |  F
#   #  2 :  F  |  T
#   #  3 :  T  |  F
#   #  4 :  T  |  T
#   # sel = 1
#   # cases  = list(np.array([0,4,8])+sel-1)
#   # cases  = [4,5,6,7]
#   cases  = list(np.arange(32))
#   levels = [1,2,3,4]
#   vars   = [1]
#   norms  = [2]
#   layers = [0]
#   markersize = 8
#   fillstyle='none'
#   # mapping_dict  = { "group" : "color",
#   #                   "case"  : "null",
#   #                   "var"   : "null",
#   #                   "norm"  : "linestyle",
#   #                   "layer" : "null",
#   #                   "iter"  : "marker",
#   #                 }
#   mapping_dict  = { "group" : "null",
#                     "case"  : "color",
#                     "level" : "linestyle",
#                     "var"   : "null",
#                     "norm"  : "null",
#                     "layer" : "null",
#                     }
#   fig, axs = plt.subplots(nrows=1, ncols=1, figsize=(7.5, 5.5))
#   axs, labels = plot_ERR_from_param_refine_dict( DE_dict,
#                                             mapping_dict,
#                                             DE_key=DE_key,
#                                             cases=cases,
#                                             levels=levels,
#                                             vars=vars,
#                                             norms=norms,
#                                             layers=layers,
#                                             markersize=markersize,
#                                             fillstyle=fillstyle,
#                                             ax=axs )
#   bbox = axs.dataLim
#   start_exp = np.floor(np.log10(bbox.ymin))
#   end_exp   = np.ceil(np.log10(bbox.ymax))
#   ylimits = 10.**np.array([start_exp,end_exp])
#   axs.set_ylim(ylimits)
#   axs.yaxis.set_minor_formatter(ticker.NullFormatter())
#   axs.yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.linspace(0.,1.,11), numticks=1000))
#   axs.yaxis.set_major_locator(ticker.LogLocator(base=10.0, subs=(1.,), numticks=1000))
#   # axs.legend(ncols=3,loc='lower left',framealpha=1.0)
#   plt.show(block=False)
#   plt.show(block=False)
#   dumb = 1