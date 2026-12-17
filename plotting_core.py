from pathlib import Path
import itertools
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import common_utils as util

lines = {
  "solid"            : "solid",
  "dashed"           : "dashed",
  "dotted"           : "dotted",
  "dashdot"          : "dashdot",
  "long_dash"        : (5, (10, 3)),
  "dense_dot"        : (0, (1, 1)),
  "dashdotdot"       : (0, (3, 5, 1, 5, 1, 5)),
  "loose_dashdotdot" : (0, (3, 10, 1, 10, 1, 10)),
  "dash"             : (0, (5, 5)),
  "loose_dot"        : (0, (1, 10)),
  "dot"              : (0, (1, 5)),
  "loose_dash"       : (0, (5, 10)),
  "dense_dash"       : (0, (5, 1)),
  "loose_dashdot"    : (0, (3, 10, 1, 10)),
  "dashdot"          : (0, (3, 5, 1, 5)),
  "dense_dashdot"    : (0, (3, 1, 1, 1)),
  "dense_dashdotdot" : (0, (3, 1, 1, 1, 1, 1)),
}
markers = ['o', 's', 'd', '^', 'v', '<', '>', '1', '2', '3', '4', 'p', '*', 'h', '+', 'x']
default_colors = plt.cm.tab10.colors

class data_channel:
  """channel class

  Bind one data parameter (e.g. 'norm') to one visual property (e.g. 'linestyle').
  Channel('norm', 'linestyle', {'L1': '-', 'L2': '--', 'Linf': ':'})
  """
  parameter : any
  property  : any
  mapping   : dict
  def __init__(self, parameter, property, mapping, title=None):
    self.parameter = parameter
    self.property  = tuple(property) if isinstance(property, (list, tuple)) else property
    self.mapping   = mapping
    if title is None: title = parameter
    self.title = title

class line_styler:
  """line_styler class
  
  Compose line kwargs per case from specified data_channels

  channels       : list of data_channels
  base_args      : kwargs applied to every line
  highlight_args : kwargs applied to emphasized lines
  muted_args     : kwargs applied to all others *when* something is emphasized
  """
  channels       : list
  base_args      : dict
  highlight_args : dict
  muted_args     : dict

  def __init__( self,
                channels,
                base_args=None,
                highlight_args=None,
                muted_args=None ):
    self.channels       = channels
    self.base_args      = dict(base_args or {})
    self.highlight_args = dict(highlight_args or {})
    self.muted_args     = dict(muted_args or {})
    # self.base_args      = base_args if base_args is not None else {}
    # self.highlight_args = highlight_args if highlight_args is not None else {}
    # self.muted_args     = muted_args if muted_args is not None else {}

  def __call__(self, values, emphasis=None):
    # __call__ lets the clas instance behave like a function
    s = dict(self.base_args)          # copy the base dictionary
    for ch in self.channels:     # loop over all channels
      if ch.parameter in values: # update specified values
        # allows multiple properties to be updated
        if isinstance(ch.property,tuple):
          s.update(zip(ch.property,ch.mapping[values[ch.parameter]]))
        else:
          if ch.property in s:
            if s[ch.property] != ch.mapping[values[ch.parameter]]:
              s[ch.property] = (s[ch.property],ch.mapping[values[ch.parameter]])
            else:
              s[ch.property] = ch.mapping[values[ch.parameter]]  
          else:
            s[ch.property] = ch.mapping[values[ch.parameter]]
          
    if emphasis is True:
      s.update(self.highlight_args)
    elif emphasis is False:
      s.update(self.muted_args)
    return s

  def channel_handles(self, ch):
    """Legend proxy artists for one channel"""
    handles = []
    for val, vis in ch.mapping.items():
      st = dict(self.base_args)
      # allows multiple properties to be updated
      if isinstance(ch.property,tuple):
        st.update(zip(ch.property,vis))
      else:
        st[ch.property] = vis
      if ch.property == "marker":
        st.update(linestyle="None", color="k")     # marker-only handle
      elif ch.property == "linestyle":
        st.update(color="k", marker=None)          # line-only handle
      handles.append(Line2D([], [], label=str(val), **st))
    return handles

  def add_channel_legend(self, ax, parameter, loc, **kw):
    from matplotlib.legend_handler import HandlerTuple
    ch = next(c for c in self.channels if c.parameter == parameter)
    leg = ax.legend(handles=self.channel_handles(ch),
                    title=ch.title,
                    loc=loc,
                    framealpha=0.9,
                    **kw)
    ax.add_artist(leg)   # required so multiple legends can coexist
    return leg


def matches(values, pattern):
  return pattern is not None and all(values.get(k) == v for k, v in pattern.items())

def plot_lines(ax, cases, styler, xkey="x", ykey="y", highlight=None):
  """cases: [{'values': {param: value, ...}, 'x': array, 'y': array}, ...].
  Lines matching `highlight` (a subset dict, e.g. {'variable': 'rho'}) are
  emphasized and drawn on top."""
  ordered = sorted(cases, key=lambda c: matches(c["values"], highlight))
  for c in ordered:
    emph = matches(c["values"], highlight) if highlight else None
    st = styler(c["values"], emphasis=emph)
    ax.plot(c[xkey], c[ykey], zorder=6 if emph else 2, **st)

# def make_cases(case_dict,x,y_array):
#   case_values = [case_dict.keys()

if __name__ == "__main__":
  from itertools import product
  VARS, NORMS, ITERS = ["rho", "u", "v", "p"], ["L1", "L2", "Linf"], [0,1]

  vm = {"rho":0,
        "u":1,
        "v":2,
        "p":4}
  nm = {"L1":0,
        "L2":1,
        "Linf":2}
  
  channels = []
  
  channels.append( data_channel("variable",
                                  ["marker",'color'],
                                  dict( zip(VARS,zip(markers,plt.cm.tab10.colors))) ))
  channels.append( data_channel("iter",
                                "linestyle",
                                {0: "-",
                                 1: (0, (5, 2)),}) )
  # channels.append( data_channel("variable",
  #                               "color",
  #                               dict( zip(VARS,plt.cm.tab10.colors)) ))
  # channels.append( data_channel("norm",
  #                               "linestyle",
  #                               {"L1": "-",
  #                                "L2": (0, (5, 2)),
  #                                "Linf": (0, (1, 1))}) )
  # channels.append( data_channel("iter",
  #                               "marker",
  #                               {0: 's',
  #                                200: 'o'}))

  base_args = dict( linewidth=2,
                    markersize=8,
                    markevery=1, )
  highlight = dict( linewidth=3,
                    markersize=15, )
  mute      = {} #dict( alpha=0.5 )
  styler = line_styler( channels=channels,
                        base_args=base_args,
                        highlight_args=highlight,
                        muted_args=mute,
                      )

  filename ='/mnt/c/Users/Will/Downloads/error_norms_parabola_curv.h5'
  DE_dict = util.read_hdf5_dict(filename)

  h = np.sqrt(DE_dict["N1"])
  error = np.squeeze( DE_dict['DE_corrected_primitive'][-1,:,:,:,:,0] )

  cases = [{"values": {"variable": v, "norm": n, "iter": i},
            "x": h,
            "y": error[:, vm[v], nm[n], i]}
          for v, n, i in product(VARS, NORMS, ITERS)]

  fig, ax = plt.subplots(figsize=(8, 6))
  plot_lines(ax, cases, styler, highlight={"variable": "rho", "norm": "L2", "iter": 200})
  ax.set(xscale="log", yscale="log", xlabel="$(N_{cells})^{1/2}$", ylabel="Error Norm")
  ax.set_xlim(10,1000)
  leg = styler.add_channel_legend(ax, "variable", "lower left")
  [x0,y0,width,height] = leg.get_window_extent().transformed(ax.transAxes.inverted()).bounds
  # leg = styler.add_channel_legend(ax, "norm",     "lower left",bbox_to_anchor=(x0+width,y0))
  # [x0,y0,width,height] = leg.get_window_extent().transformed(ax.transAxes.inverted()).bounds
  leg = styler.add_channel_legend(ax, "iter",       "lower left", bbox_to_anchor=(x0+width,y0))
  plt.show(block=False)
  dumb = 1