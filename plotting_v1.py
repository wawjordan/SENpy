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


def plot_error_norm_line( N: np.ndarray,
                          DE_slice: np.ndarray,
                          ndim=None,
                          ax=None,
                          **kwargs):
  # N: grid refinement measure (e.g. (N_cells)^(1/2)) (slice of ndarray)
  # DE_slice: slice of ndarray
  # ndim: number of spatial dimensions for the simulation
  # ax: axes object
  if ax is None:
    ax = plt.gca()
  DE = DE_slice.flatten()
  DE[DE==0] = np.nan
  if ndim is None:
    ax.plot( N.flatten(), DE, **kwargs)
  else:
    ax.plot( N.flatten()**(1./ndim), DE, **kwargs)
  return ax


def plot_ooa_line(N: np.ndarray,
                  DE_slice: np.ndarray,
                  ndim=None,
                  r=2,
                  ax=None,
                  **kwargs):
  # N: grid refinement measure (e.g. (N_cells)^(1/2)) (slice of ndarray)
  # DE_slice: slice of ndarray
  # ndim: number of spatial dimensions for the simulation
  # r: refinement factor; assumed as 2 unless specified
  # ax: axes object
  if ax is None:
    ax = plt.gca()
  DE = DE_slice.flatten()
  OOA = np.full_like(DE, np.nan)
  with np.errstate(invalid='ignore', divide='ignore'): # suppress NaN warnings for this calc
    for i in range(1, len(DE)):
      OOA[i] = np.log( DE[i-1] / DE[i] ) / np.log(r)
      OOA[i] = np.nan_to_num( OOA[i], nan=np.nan, posinf=np.nan, neginf=np.nan)

  if ndim is None:
    ax.plot( N.flatten(), OOA, **kwargs)
  else:
    ax.plot( N.flatten()**(1./ndim), OOA, **kwargs)
  return ax


def preplot_from_param_refine_F_dict( F_dict,
                                      F_key=None,
                                      cases=None,
                                      levels=None,
                                      vars=0,
                                      iters=0):
  # preprocessing arguments for plotting force errors or OOA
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

  iters_tmp = []
  if not isinstance(iters, list): # simplest case, a single scalar input
    iters_tmp = [[iters] for _ in F_key_]
  else:
    if len(iters)!=len(F_key_):
      raise ValueError(f"number of iteration inputs should be scalar or match the number of F_keys")
    if not isinstance(iters[0], list): # if it is a single level list
      iters_tmp = [[iter] for iter in iters]
    else:
      if isinstance(iters[0][0],list): # if it is a list of list of lists
        raise ValueError(f"iteration inputs may be at most doubly nested")
      iters_tmp = iters # otherwise, should be fine
  iters_tmp2 = [ np.arange(n_iters) if (-2 in iter) else iter for iter in iters_tmp ]

  iters_ = [ [0] if 'Primal' in key else iters_tmp2[i] for i, key in enumerate(F_key_)]

  return F_key_, cases_, levels_, vars_, iters_


def collect_legend_info_forces( F_key,
                                cases,
                                vars,
                                iters,
                                mapping_dict):
  # mapping_dict : provides a map for [colors/lines/markers] to data
  # Example:
  # mapping_dict  = { "group" : "color",
  #                   "case"  : "marker",
  #                   "var"   : "null",
  #                   "iter"  : "null",
  #                 }
  # cycle_dict = { "color"     : colors,
  #                "linestyle" : lines,
  #                "marker"    : markers,
  #                "null"      : [None]
  #               }
  alphas = [ np.full_like(iter, 1.,dtype='float') for iter in iters ]
  for j,a in enumerate(alphas):
    if a.size > 2:
      alphas[j][1:-2] = 0.5

  # invert the mapping_dict
  # this takes a line style and outputs a the dimension it maps to
  style_dict = { key: [None] for key in cycle_dict }
  for key, value in mapping_dict.items():
    style_dict[value] = key

  # copy mapping_dict to be container for the cycle components
  map_dict = mapping_dict.copy()
  
  labels    = []
  cyc1 = itertools.cycle(cycle_dict[mapping_dict["group"]])
  for j,key in enumerate(F_key): # group loop
    map_dict["group"] = next(cyc1)
    cyc2 = itertools.cycle(cycle_dict[mapping_dict["case"]])
    for case_num, _ in enumerate(cases): # case loop
      map_dict["case"] = next(cyc2)
      cyc3 = itertools.cycle(cycle_dict[mapping_dict["var"]])
      for var in vars: # var loop
        map_dict["var"] = next(cyc3)
        cyc4 = itertools.cycle(cycle_dict[mapping_dict["iter"]])
        for i, iter in enumerate(iters[j]): # iter loop
          map_dict["iter"] = next(cyc4)
          labels.append({ "key_name"   : key,
                          "case_num"   : case_num,
                          "type_name"  : force_type_info[key][0],
                          "var_name"   : force_type_info[key][1][force_key[var]],
                          "iteration"  : iter,
                          "color"      : map_dict[style_dict["color"]],
                          "marker"     : map_dict[style_dict["marker"]],
                          "line_style" : map_dict[style_dict["linestyle"]],
                          "line_alpha" : alphas[j][i]
                        } )
  lbls = []
  if mapping_dict["group"] != "null":
    cyc1 = itertools.cycle(cycle_dict[mapping_dict["group"]])
    for j,key in enumerate(F_key): # group loop
      lbls.append({force_type_info[key][0] : {mapping_dict["group"]:next(cyc1)} })
  if mapping_dict["case"] != "null":
    cyc2 = itertools.cycle(cycle_dict[mapping_dict["case"]])
    for case_num in cases: # case loop
      lbls.append({f"case {case_num}" : {mapping_dict["case"]:next(cyc2)} })
  if mapping_dict["var"] !="null":
    unique_vars = list(dict.fromkeys(d["var_name"] for d in labels if "var_name" in d))
    cyc3 = itertools.cycle(cycle_dict[mapping_dict["var"]])
    for i, var in enumerate(vars): # var loop
      lbls.append({unique_vars[i] : {mapping_dict["var"]:next(cyc3)} })
  if mapping_dict["iter"] !="null":
    cyc4 = itertools.cycle(cycle_dict[mapping_dict["iter"]])
    for i, iter in enumerate(iters[j]): # iter loop
      if iter==-1:
        lbls.append({"last iter" : {mapping_dict["iter"]:next(cyc4)} })
      else:
        lbls.append({f"iter {iter}" : {mapping_dict["iter"]:next(cyc4)} })
  return labels, lbls

def plot_force_ERR_from_param_refine_dict(F_dict,
                                          mapping_dict,
                                          F_key=None,
                                          r=2,
                                          ooa=False,
                                          ndim=None,
                                          cases=None,
                                          levels=None,
                                          vars=0,
                                          iters=0,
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
  F_key_, cases_, levels_, vars_, iters_ = preplot_from_param_refine_F_dict( 
                             F_dict,F_key=F_key,cases=cases, levels=levels, vars=vars,iters=iters )
  labels, lbls = collect_legend_info_forces( F_key_, cases_, vars_, iters_, mapping_dict )
  # Only single block right now
  DE = [F_dict[key]['blck 001'] for key in F_key_]
  N  = np.array(F_dict['N1'])
  cnt = -1
  for j,de in enumerate(DE):
    for case in cases_:
      for var in vars_:
        for iter in iters_[j]:
          cnt += 1
          if ooa:
            ax = plot_ooa_line( N, 
                                de[force_key[var]][case,levels_,iter], 
                                r=r, 
                                ndim=ndim, 
                                ax=ax, 
                                color=labels[cnt]["color"], 
                                marker=labels[cnt]["marker"], 
                                linestyle=labels[cnt]["line_style"], 
                                alpha=labels[cnt]["line_alpha"],
                                **kwargs )
          else:
            ax = plot_error_norm_line(N, 
                                      de[force_key[var]][case,levels_,iter], 
                                      ndim=ndim, 
                                      ax=ax, 
                                      color=labels[cnt]["color"], 
                                      marker=labels[cnt]["marker"], 
                                      linestyle=labels[cnt]["line_style"], 
                                      alpha=labels[cnt]["line_alpha"],
                                      **kwargs )
  
  for lbl in lbls:
    for key, value in lbl.items():
      if "color" in value:
        ax.plot( np.nan, np.nan, label=key, **value, **kwargs)
      else:
        ax.plot( np.nan, np.nan, color="black", label=key, **value, **kwargs)
  ax.set_xscale('log')
  ax.set_axisbelow(True)
  ax.grid(True, which='both', axis='both')
  ax.grid(which='major', linestyle='-', linewidth=0.8, color='black')
  ax.grid(which='minor', linestyle=':', linewidth=0.5, color='gray')
  if ndim is not None:
    x_label = r"$(N_{cells})^{1/" + f"{ndim}" + r"}$"
    ax.set_xlabel(fr"{x_label}")
  else:
    ax.xlabel(r"N_{cells}")
  if ooa:
    ax.set_ylabel('Observed Order of Accuracy')
  else:
    ax.set_ylabel('Error')
    ax.set_yscale('log')
  return ax, labels

def preplot_from_param_refine_DE_dict(DE_dict,
                                      DE_key=None,
                                      cases=None,
                                      levels=None,
                                      vars=0,
                                      norms=0,
                                      iters=0,
                                      layers=0):
  # preprocessing arguments for plotting DE norms or OOA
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

  iters_tmp = []
  if not isinstance(iters, list): # simplest case, a single scalar input
    iters_tmp = [[iters] for _ in DE_key_]
  else:
    if len(iters)!=len(DE_key_):
      raise ValueError(f"number of iteration inputs should be scalar or match the number of DE_keys")
    if not isinstance(iters[0], list): # if it is a single level list
      iters_tmp = [[iter] for iter in iters]
    else:
      if isinstance(iters[0][0],list): # if it is a list of list of lists
        raise ValueError(f"iteration inputs may be at most doubly nested")
      iters_tmp = iters # otherwise, should be fine
  iters_tmp2 = [ np.arange(n_iters) if (-2 in iter) else iter for iter in iters_tmp ]

  iters_ = [ [0] if 'primal' in key else iters_tmp2[i] for i, key in enumerate(DE_key_)]

  return DE_key_, cases_, levels_, vars_, norms_, iters_, layers_

def collect_legend_info(DE_key,
                        cases,
                        vars,
                        norms,
                        iters,
                        layers,
                        mapping_dict):
  # mapping_dict : provides a map for [colors/lines/markers] to data
  # Example:
  # mapping_dict  = { "group" : "color",
  #                   "case"  : "marker",
  #                   "var"   : "null",
  #                   "norm"  : "line",
  #                   "layer" : "null",
  #                   "iter"  : "null",
  #                 }
  alphas = [ np.full_like(iter, 1.,dtype='float') for iter in iters ]
  for j,a in enumerate(alphas):
    if a.size > 2:
      alphas[j][1:-2] = 0.5

  # invert the mapping_dict
  # this takes a line style and outputs a the dimension it maps to
  style_dict = { key: [None] for key in cycle_dict }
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
      cyc3 = itertools.cycle(cycle_dict[mapping_dict["var"]])
      for var in vars: # var loop
        map_dict["var"] = next(cyc3)
        cyc4 = itertools.cycle(cycle_dict[mapping_dict["norm"]])
        for norm in norms: # norm loop
          map_dict["norm"] = next(cyc4)
          cyc5 = itertools.cycle(cycle_dict[mapping_dict["iter"]])
          for i, iter in enumerate(iters[j]): # iter loop
            map_dict["iter"] = next(cyc5)
            cyc6 = itertools.cycle(cycle_dict[mapping_dict["layer"]])
            for layer in layers: # layer loop
              map_dict["layer"] = next(cyc6)
              labels.append({ "key_name"   : key,
                              "case_num"   : case_num,
                              "type_name"  : type_info[key][0],
                              "var_name"   : type_info[key][1][var],
                              "norm_name"  : norm_text[norm],
                              "iteration"  : iter,
                              "layer_num"  : layer,
                              "color"      : map_dict[style_dict["color"]],
                              "marker"     : map_dict[style_dict["marker"]],
                              "line_style" : map_dict[style_dict["linestyle"]],
                              "line_alpha" : alphas[j][i]
                            } )
  lbls = []
  if mapping_dict["group"] != "null":
    cyc1 = itertools.cycle(cycle_dict[mapping_dict["group"]])
    for j,key in enumerate(DE_key): # group loop
      lbls.append({type_info[key][0] : {mapping_dict["group"]:next(cyc1)} })
  if mapping_dict["case"] != "null":
    cyc2 = itertools.cycle(cycle_dict[mapping_dict["case"]])
    for case_num in cases: # case loop
      lbls.append({f"case {case_num}" : {mapping_dict["case"]:next(cyc2)} })
  if mapping_dict["var"] !="null":
    unique_vars = list(dict.fromkeys(d["var_name"] for d in labels if "var_name" in d))
    cyc3 = itertools.cycle(cycle_dict[mapping_dict["var"]])
    for i, var in enumerate(vars): # var loop
      lbls.append({unique_vars[i] : {mapping_dict["var"]:next(cyc3)} })
  if mapping_dict["norm"] !="null":
    cyc4 = itertools.cycle(cycle_dict[mapping_dict["norm"]])
    for norm in norms: # norm loop
      lbls.append({norm_text[norm] : {mapping_dict["norm"]:next(cyc4)} })
  if mapping_dict["iter"] !="null":
    cyc5 = itertools.cycle(cycle_dict[mapping_dict["iter"]])
    for i, iter in enumerate(iters[j]): # iter loop
      if iter==-1:
        lbls.append({"last iter" : {mapping_dict["iter"]:next(cyc5)} })
      else:
        lbls.append({f"iter {iter}" : {mapping_dict["iter"]:next(cyc5)} })
  if mapping_dict["layer"] !="null":
    cyc6 = itertools.cycle(cycle_dict[mapping_dict["layer"]])
    for layer in layers: # layer loop
      lbls.append({f"layer {layer}" : {mapping_dict["layer"]:next(cyc6)} })
  return labels, lbls

def plot_ERR_from_param_refine_dict(DE_dict,
                                    mapping_dict,
                                    DE_key=None,
                                    r=2,
                                    ooa=False,
                                    ndim=None,
                                    cases=None,
                                    levels=None,
                                    vars=0,
                                    norms=0,
                                    iters=0,
                                    layers=0,
                                    ax=None,
                                    **kwargs):
  # DE_dict: dictionary from the function 'parametric_refinement_error_norms'
  # mapping_dict: dictionary that specifies what linestyle element applies to which variables
  # DE_key: which field in DE_dict will be plotted (defaults to 'DE_primal_primitive')
  # ndim: number of spatial dimensions for the simulation
  # cases: which cases to plot (default to all)
  # levels: which grid levels to plot (default to all)
  # vars: which variables to plot (default to all)
  # norms: which norms to plot (default to 1)
  # iters: which iterative corrections to plot (default to last)
  # layers: which number of excluded layers (default to no excluded layers)
  # n_dim: number of spatial dimensions for the simulation
  # r: refinement factor; assumed as 2 unless specified
  # ax: axes object
  DE_key_, cases_, levels_, vars_, norms_, iters_, layers_ = preplot_from_param_refine_DE_dict( 
                             DE_dict,
                             DE_key=DE_key,
                             cases=cases,
                             levels=levels,
                             vars=vars,
                             norms=norms,
                             iters=iters,
                             layers=layers)
  labels, lbls = collect_legend_info( DE_key_,
                                      cases_,
                                      vars_,
                                      norms_,
                                      iters_,
                                      layers_,
                                      mapping_dict )
  DE = [np.array(DE_dict[key]) for key in DE_key_]
  N  = np.array(DE_dict['N1'])
  cnt = -1
  for j,de in enumerate(DE):
    for case in cases_:
      for var in vars_:
        for norm in norms_:
          for iter in iters_[j]:
            for layer in layers_:
              cnt += 1
              if ooa:
                ax = plot_ooa_line( N, 
                                    de[case,levels_,var,norm,iter,layer], 
                                    r=r, 
                                    ndim=ndim, 
                                    ax=ax, 
                                    color=labels[cnt]["color"], 
                                    marker=labels[cnt]["marker"], 
                                    linestyle=labels[cnt]["line_style"], 
                                    alpha=labels[cnt]["line_alpha"],
                                    **kwargs )
              else:
                ax = plot_error_norm_line(N, 
                                          de[case,levels_,var,norm,iter,layer], 
                                          ndim=ndim, 
                                          ax=ax, 
                                          color=labels[cnt]["color"], 
                                          marker=labels[cnt]["marker"], 
                                          linestyle=labels[cnt]["line_style"], 
                                          alpha=labels[cnt]["line_alpha"],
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
  ax.set_xscale('log')
  ax.set_axisbelow(True)
  ax.grid(True, which='both', axis='both')
  ax.grid(which='major', linestyle='-', linewidth=0.8, color='black')
  ax.grid(which='minor', linestyle=':', linewidth=0.5, color='gray')
  if ndim is not None:
    x_label = r"$(N_{cells})^{1/" + f"{ndim}" + r"}$"
    ax.set_xlabel(fr"{x_label}")
  else:
    ax.xlabel(r"N_{cells}")
  if ooa:
    ax.set_ylabel('Observed Order of Accuracy')
  else:
    ax.set_ylabel('Error Norm')
    ax.set_yscale('log')
  return ax, labels

def find_unique_subsets(data_list):
    unique_subsets = set()
    result = []
    
    for d in data_list:
        # Sort items so that {'a': 1, 'b': 2} matches {'b': 2, 'a': 1}
        fs = frozenset(d.items())
        if fs not in unique_subsets:
            unique_subsets.add(fs)
            result.append(dict(fs))
            
    return result

if __name__ == "__main__":
  plt.rcParams['font.size'] = 16
  plt.rcParams["lines.markersize"] = 10
  plt.rcParams['lines.markeredgewidth'] = 2.5
  plt.rcParams['lines.linewidth'] = 3
  markersize = 8
  fillstyle='none'
  # filename ='/mnt/c/Users/wajordan/Downloads/test.h5'
  #   filename ='/mnt/c/Users/wajordan/Downloads/error_norms_ringleb_2.h5'
  filename ='/mnt/c/Users/wajordan/Downloads/error_norms_parabola_curv_2.h5'
  DE_dict = read_hdf5_dict(filename)
  # DE_key = ['DE_corrected_primitive']
  # cases  = [1,5,9,13]
  # cases  = [3,7,11,15]
  # cases  = [0,4,8]
  # cases  = [i for i in range(8)]
  # sel: MMS | Slip
  #  1 :  F  |  F
  #  2 :  F  |  T
  #  3 :  T  |  F
  #  4 :  T  |  T
#   sel = 1
#   cases  = list(np.array([4,8])+sel-1)
#   DE_key = ['DE_primal_primitive','DE_corrected_primitive']

  # DE_key = ['TE_exact','TE_error']
  # cases  = 2
  # vars   = [0,1,2,4]
  # norms  = [1]
  # iters  = [[0],[0,1,10,20,200]]
  # ndim   = 2
  # mapping_dict  = { "group" : "linestyle",
  #                   "case"  : "null",
  #                   "var"   : "marker",
  #                   "norm"  : "null",
  #                   "layer" : "null",
  #                   "iter"  : "color",
  #                   }
  # DE_key = ['TE_exact','TE_error']
  DE_key = ['DE_primal_primitive','DE_corrected_primitive']
  # cases  = [0,1,2,3,4,5,6,7,8]
  cases  = [0,8]
  vars   = [1]
  norms  = [1]
  # iters  = [[0],[0,1,10,20,200]]
  iters  = [[0,1,10,20,200],[0,1,10,20,200]]
  # iters = [list(np.arange(0,201,step=10)),list(np.arange(0,201,step=10))]
  ndim   = 2
  mapping_dict  = { "group" : "linestyle",
                    "case"  : "color",
                    "var"   : "marker",
                    "norm"  : "null",
                    "layer" : "null",
                    "iter"  : "null",
                    }
  fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(7.5, 5.5))

  for i,ooa in enumerate([False,True]):
    axs[i], labels = plot_ERR_from_param_refine_dict( DE_dict,
                                              mapping_dict,
                                              DE_key=DE_key,
                                              cases=cases,
                                              vars=vars,
                                              norms=norms,
                                              iters=iters,
                                              ndim=ndim,
                                              markersize=markersize,
                                              fillstyle=fillstyle,
                                              ooa=ooa,
                                              ax=axs[i] )
  axs[0].set_xlim(10,1000)
  axs[1].set_xlim(10,1000)

  start_order = -1
  end_order   = 5
  bbox = axs[0].dataLim
  start_exp = np.floor(np.log10(bbox.ymin))
  end_exp   = np.ceil(np.log10(bbox.ymax))
  ylimits = 10.**np.array([start_exp,end_exp])
  axs[0].set_ylim(ylimits)
  axs[0].yaxis.set_minor_formatter(ticker.NullFormatter())
  axs[0].yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.linspace(0.,1.,11), numticks=1000))
  axs[0].yaxis.set_major_locator(ticker.LogLocator(base=10.0, subs=(1.,), numticks=1000))

  axs[1].set_ylim(start_order,end_order)
  axs[1].yaxis.set_minor_formatter(ticker.NullFormatter())
  axs[1].set_yticks(np.linspace(start_order,end_order,2*(end_order-start_order)+1), minor=True)
  axs[1].legend(ncols=3,loc='lower center',framealpha=1.0)
  plt.show(block=False)
  dumb = 1




# if __name__ == "__main__":
#   plt.rcParams['font.size'] = 16
#   plt.rcParams["lines.markersize"] = 10
#   plt.rcParams['lines.markeredgewidth'] = 2.5
#   plt.rcParams['lines.linewidth'] = 3
#   # filename ='/mnt/c/Users/wajordan/Downloads/test_force_errors.h5'
#   filename ='/mnt/c/Users/Will/Downloads/force_errors_ringleb_1.h5'
#   F_dict = read_hdf5_dict(filename)
#   F_key = ['Primal_forces','Corrected_reconstructed_forces']
# #   # sel: MMS | Slip
# #   #  1 :  F  |  F
# #   #  2 :  F  |  T
# #   #  3 :  T  |  F
# #   #  4 :  T  |  T
#   sel = 4
#   cases  = list(np.array([0,4,8])+sel-1)
#   vars   = ["xj0","yj0","xj1","yj1"]
#   iters  = [[0],[5]]
#   # iters  = [[0],[i for i in range(0,200)]]
#   ndim   = 2
#   markersize = 8
#   fillstyle='none'
#   mapping_dict  = { "group" : "linestyle",
#                     "case"  : "marker",
#                     "var"   : "color",
#                     "iter"  : "null",
#                     }
#   fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(7.5, 5.5))

#   for i,ooa in enumerate([False,True]):
#     axs[i], labels = plot_force_ERR_from_param_refine_dict( F_dict,
#                                               mapping_dict,
#                                               F_key=F_key,
#                                               cases=cases,
#                                               vars=vars,
#                                               iters=iters,
#                                               ndim=ndim,
#                                               markersize=markersize,
#                                               fillstyle=fillstyle,
#                                               ooa=ooa,
#                                               ax=axs[i] )
#   axs[0].set_xlim(10,1000)
#   axs[1].set_xlim(10,1000)

#   bbox = axs[0].dataLim
#   start_exp = np.floor(np.log10(bbox.ymin))
#   end_exp   = np.ceil(np.log10(bbox.ymax))
#   start_order = 0
#   end_order   = 6
#   ylimits = 10.**np.array([start_exp,end_exp])
#   axs[0].set_ylim(ylimits)
#   axs[0].yaxis.set_minor_formatter(ticker.NullFormatter())
#   axs[0].yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=np.linspace(0.,1.,11), numticks=1000))
#   axs[0].yaxis.set_major_locator(ticker.LogLocator(base=10.0, subs=(1.,), numticks=1000))

#   axs[1].set_ylim(start_order,end_order)
#   axs[1].yaxis.set_minor_formatter(ticker.NullFormatter())
#   axs[1].set_yticks(np.linspace(start_order,end_order,2*(end_order-start_order)+1), minor=True)
#   axs[1].legend(ncols=2,loc='lower center',framealpha=1.0)
#   plt.show(block=False)
#   dumb = 1

  