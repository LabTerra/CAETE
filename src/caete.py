# -*-coding:utf-8-*-
# "CAETÊ"
# Author:  João Paulo Darela Filho & Bianca Rius
"""
Copyright 2017- LabTerra

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""

import os
import sys
import copy
import _pickle as pkl
import random as rd
from threading import Thread
from time import sleep
from pathlib import Path
import warnings
import bz2
import gc

from joblib import load, dump
import cftime
import numpy as np
from numpy import log as ln
from hydro_caete import soil_water, net_radiation
from caete_module import global_par as gp
from caete_module import budget as model
from caete_module import budget_allom as model_allom
from caete_module import water as st
from caete_module import photo as m
from caete_module import soil_dec

NO_DATA = [-9999.0, -9999.0]
print(f"RUNNING CAETÊ with {gp.npls} Plant Life Strategies")
# GLOBAL
out_ext = ".pkz"
npls = gp.npls
runplotp = False
#RECRUTAMENTO
CMIN = gp.cmin
SEEDLING_C = {      #carbono inicial (kgC/m2) das PLS recrutadas
    "cleaf": 1.0,
    "croot": 0.8,
    "csto": 0.1,
    "csap": 0.1,     
    "cheart": 0.0,   
}
DONOR_POOLS = ("cleaf", "croot", "csto", "csap", "cheart") #compartimentos dos quais o C é retirado das PLS pré-existentes -> confirmar se é necessário aqui

while True:
    maskp = input("THREE MASK OPTIONS: AMAZON BIOME (a); PAN-AMAZON (b) OR PLOT RUN (c): ")
    if maskp == 'b':
        mask = np.load("../input/mask/mask_raisg-360-720.npy")
        break
    if maskp == 'a':
        mask = np.load("../input/mask/mask_BIOMA.npy")
        break
    if maskp == 'c':
        mask = np.load("../input/mask/mask_raisg-360-720.npy")
        runplotp = True
        break

while True:
    version_allom = input('Which version? (1: allom/2: nutri_cycle/3: allom + nutri_cycle) ')

    # allom: allometric version (run_caete_allom)
    # allom_nutri: allometric version with the nutrient cycle on
    allom_nutri = False

    if version_allom == '1':
        allom = True
        print('')
        print('You are using the version considering allometry constraints without nutrient cycle')
        print('')
        break
    if version_allom == '2':
        allom = False
        print('')
        print('You are using the version with fix proportion to allocation and considering nutrient cycle')
        print('')
        break
    if version_allom == '3':
        allom = True
        allom_nutri = True
        print('')
        print('You are using the version considering allometry constraints and nutrient cycle')
        print('')
        break


Pan_Amazon_RECTANGLE = "y = 160:221 x = 201:272"

Pan_Amazon_CORNERS = {'ulc': (201, 160),
                      'lrc': (271, 220)}


run_breaks_hist = [('19790101', '19791231'), 
                   ('19800101', '19801231'), 
                   ('19810101', '19811231'), 
                   ('19820101', '19821231'), 
                   ('19830101', '19831231'), 
                   ('19840101', '19841231'), 
                   ('19850101', '19851231'), 
                   ('19860101', '19861231'), 
                   ('19870101', '19871231'),
                   ('19880101', '19881231'),
                   ('19890101', '19891231'), 
                   ('19900101', '19901231'), 
                   ('19910101', '19911231'),
                   ('19920101', '19921231'), 
                   ('19930101', '19931231'), 
                   ('19940101', '19941231'), 
                   ('19950101', '19951231'), 
                   ('19960101', '19961231'), 
                   ('19970101', '19971231'), 
                   ('19980101', '19981231'), 
                   ('19990101', '19991231'), 
                   ('20000101', '20001231'), 
                   ('20010101', '20011231'), 
                   ('20020101', '20021231'), 
                   ('20030101', '20031231'), 
                   ('20040101', '20041231'), 
                   ('20050101', '20051231'), 
                   ('20060101', '20061231'), 
                   ('20070101', '20071231'), 
                   ('20080101', '20081231'), 
                   ('20090101', '20091231'), 
                   ('20100101', '20101231'), 
                   ('20110101', '20111231'), 
                   ('20120101', '20121231'), 
                   ('20130101', '20131231'), 
                   ('20140101', '20141231'), 
                   ('20150101', '20151231'),
                   ('20160101', '20161231')]

#regular run bresk hist
# [('19790101', '19801231'),
#                    ('19810101', '19821231'),
#                    ('19830101', '19841231'),
#                    ('19850101', '19861231'),
#                    ('19870101', '19881231'),
#                    ('19890101', '19901231'),
#                    ('19910101', '19921231'),
#                    ('19930101', '19941231'),
#                    ('19950101', '19961231'),
#                    ('19970101', '19981231'),
#                    ('19990101', '20001231'),
#                    ('20010101', '20021231'),
#                    ('20030101', '20041231'),
#                    ('20050101', '20061231'),
#                    ('20070101', '20081231'),
#                    ('20090101', '20101231'),
#                    ('20110101', '20121231'),
#                    ('20130101', '20141231'),
#                    ('20150101', '20161231')]

run_breaks_CMIP5_hist = [('19790101', '19801231'),
                         ('19810101', '19821231'),
                         ('19830101', '19841231'),
                         ('19850101', '19861231'),
                         ('19870101', '19881231'),
                         ('19890101', '19901231'),
                         ('19910101', '19921231'),
                         ('19930101', '19941231'),
                         ('19950101', '19961231'),
                         ('19970101', '19981231'),
                         ('19990101', '20001231'),
                         ('20010101', '20021231'),
                         ('20030101', '20041231'),
                         ('20050101', '20051231')]

run_breaks_CMIP5_proj = [('20060101', '20071231'),
                         ('20080101', '20091231'),
                         ('20100101', '20111231'),
                         ('20120101', '20131231'),
                         ('20140101', '20151231'),
                         ('20160101', '20171231'),
                         ('20180101', '20191231'),
                         ('20200101', '20211231'),
                         ('20220101', '20231231'),
                         ('20240101', '20251231'),
                         ('20260101', '20271231'),
                         ('20280101', '20291231'),
                         ('20300101', '20311231'),
                         ('20320101', '20331231'),
                         ('20340101', '20351231'),
                         ('20360101', '20371231'),
                         ('20380101', '20391231'),
                         ('20400101', '20411231'),
                         ('20420101', '20431231'),
                         ('20440101', '20451231'),
                         ('20460101', '20471231'),
                         ('20480101', '20491231'),
                         ('20500101', '20511231'),
                         ('20520101', '20531231'),
                         ('20540101', '20551231'),
                         ('20560101', '20571231'),
                         ('20580101', '20591231'),
                         ('20600101', '20611231'),
                         ('20620101', '20631231'),
                         ('20640101', '20651231'),
                         ('20660101', '20671231'),
                         ('20680101', '20691231'),
                         ('20700101', '20711231'),
                         ('20720101', '20731231'),
                         ('20740101', '20751231'),
                         ('20760101', '20771231'),
                         ('20780101', '20791231'),
                         ('20800101', '20811231'),
                         ('20820101', '20831231'),
                         ('20840101', '20851231'),
                         ('20860101', '20871231'),
                         ('20880101', '20891231'),
                         ('20900101', '20911231'),
                         ('20920101', '20931231'),
                         ('20940101', '20951231'),
                         ('20960101', '20971231'),
                         ('20980101', '20991231')]


rbrk = [run_breaks_hist, run_breaks_CMIP5_hist, run_breaks_CMIP5_proj]

warnings.simplefilter("default")

# N and P pools (g m-2) passed to daily_budget_allom when the nutrient cycle is
# off (run_caete_allom, nutri_cycle=False): large enough to never limit growth
NO_NUTRIENT_LIMITATION = 1.0e6


# AUX FUNCS

def rwarn(txt='RuntimeWarning'):
    warnings.warn(f"{txt}", RuntimeWarning)


def print_progress(iteration, total, prefix='', suffix='', decimals=1, bar_length=30):
    """FROM Stack Overflow/GIST, THANKS
    Call in a loop to create terminal progress bar

    @params:
        iteration   - Required  : current iteration (Int)
        total       - Required  : total iterations (Int)
        prefix      - Optional  : prefix string (Str)
        suffix      - Optional  : suffix string (Str)
        decimals    - Optional  : positive number of decimals in percent complete (Int)
        bar_length  - Optional  : character length of bar (Int)
    """
    bar_utf = b'\xe2\x96\x88'  # bar -> unicode symbol = u'\u2588'
    str_format = "{0:." + str(decimals) + "f}"
    percents = str_format.format(100 * (iteration / float(total)))
    filled_length = int(round(bar_length * iteration / float(total)))
    bar = '█' * filled_length + '-' * (bar_length - filled_length)

    sys.stdout.write('\r%s |%s| %s%s %s' %
                     (prefix, bar, percents, '%', suffix)),

    if iteration == total:
        sys.stdout.write('\n')
    sys.stdout.flush()


def neighbours_index(pos, matrix):
    neighbours = []
    rows = len(matrix)
    cols = len(matrix[0]) if rows else 0
    for i in range(max(0, pos[0] - 1), min(rows, pos[0] + 2)):
        for j in range(max(0, pos[1] - 1), min(cols, pos[1] + 2)):
            if (i, j) != pos:
                neighbours.append((i, j))
    return neighbours


# WARNING keep the lists of budget/carbon3 outputs updated with fortran code
def catch_out_budget(out):
    lst = ["evavg", "epavg", "phavg", "aravg", "nppavg",
           "laiavg", "rcavg", "f5avg", "rmavg", "rgavg", "cleafavg_pft", "cawoodavg_pft",
           "cfrootavg_pft", "stodbg", "ocpavg", "wueavg", "cueavg", "c_defavg", "vcmax",
           "specific_la", "nupt", "pupt", "litter_l", "cwd", "litter_fr", "npp2pay", "lnc", "delta_cveg",
           "limitation_status", "uptk_strat", 'cp', 'c_cost_cwm']

    return dict(zip(lst, out))

def catch_out_budget_allom (out):
    #dly abbreviation for daily
    #dly_c{compartment}: this is the carbon that will be the carbon's next day for each PLS
    #dly_d{compartment}: delta carbon (Ct - Ct-1)

    #dly_nsto/dly_psto: N/P reserve (g m-2) that will be the next day's reserve for each PLS

    lst = ["dly_cleaf", "dly_cwood", "dly_croot","dly_csap","dly_cheart","dly_csto",
           "dly_nsto", "dly_psto",
           "dly_dleaf", "dly_dwood", "dly_droot","dly_dsap","dly_dheart","dly_dsto",
           "cleaf_grd", "cwood_grd", "croot_grd", "csap_grd", "cheart_grd", "csto_grd",
           "evavg", "epavg", "phavg", "aravg", "nppavg", 
           "laiavg","rcavg","f5avg","rmavg","rgavg",
           "wueavg", "cueavg","vcmax","specific_la", "ocpavg",
           "nupt", "pupt", "lnc", "limitation_status",
           "litter_l", "cwd", "litter_fr", "npp2pay", "uptk_strat", "c_cost_cwm",
           "ctonfix"]
    
    return dict(zip(lst, out))


def catch_out_carbon3(out):
    lst = ['cs', 'snc', 'hr', 'nmin', 'pmin']

    return dict(zip(lst, out))


def find_coord(N, W):
    """ Given a pair of geographic (WGS84) coordinates (decimal degrees)
        returns the Y and X indices in the array (360,720//0.5° lon-lat)
        (C_contiguous) Tested only in south america"""
    Yc = round(N, 2)
    Xc = round(W, 2)

    if abs(Yc) > 89.75:
        if Yc < 0:
            Yc = -89.75
        else:
            Yc = 89.75

    if abs(Xc) > 179.75:
        if Xc < 0:
            Xc = -179.75
        else:
            Xc = 179.75

    Yind = 0
    Xind = 0

    lon = np.arange(-179.75, 180, 0.5)
    lat = np.arange(89.75, -90, -0.5)

    if True:
        while Yc < lat[Yind]:
            Yind += 1
    # else:
    #     Yind += lat.size // 2
    #     while Yc > lat[Yind]:
    #         Yind += 1
    if Xc <= 0:
        while Xc > lon[Xind]:
            Xind += 1
    else:
        Xind += lon.size // 2
        while Xc > lon[Xind]:
            Xind += 1
    
    #print('XY', Yind, Xind)
    return Yind, Xind


class grd:

    """
    Defines the gridcell object - This object stores all the input data,
    the data comming from model runs for each grid point, all the state variables and all the metadata
    describing the life cycle of the gridcell and the filepaths to the generated model outputs
    This class also provide several methods to apply the CAETÊ model with proper formated climatic and soil variables
    """

    def __init__(self, x, y, dump_folder):
        """Construct the gridcell object"""

        # CELL Identifiers
        self.x = x                            # Grid point x coordinate
        self.y = y                            # Grid point y coordinate
        self.xyname = str(y) + '-' + str(x)   # IDENTIFIES GRIDCELLS
        self.plot_name = dump_folder
        self.plot = None
        self.input_fname = f"input_data_{self.xyname}.pbz2"
        self.input_fpath = None
        self.data = None
        self.pos = (int(self.x), int(self.y))
        self.pls_table = None   # will receive the np.array with functional traits data
        self.outputs = {}       # dict, store filepaths of output data
        self.realized_runs = []
        self.experiments = 1
        # counts the execution of a time slice (a call of self.run_spinup)
        self.run_counter = 0
        self.neighbours = None

        self.ls = None          # Number of surviving plss//
        self.seedlings_bank = None #Novo objeto para o RECRUTAMENTO: array com índices das PLS que compõem o banco de plântulas
        self.grid_filename = f"gridcell{self.xyname}" 
        self.out_dir = Path(
            "../outputs/{}/gridcell{}/".format(dump_folder, self.xyname)).resolve()
        self.flush_data = None

        # Time attributes
        self.time_index = None  # Array with the time stamps
        self.calendar = None    # Calendar name
        self.time_unit = None   # Time unit
        self.start_date = None
        self.end_date = None
        self.ssize = None
        self.sind = None
        self.eind = None

        # Input data
        self.filled = False     # Indicates when the gridcell is filled with input data
        self.pr = None
        self.ps = None
        self.rsds = None
        self.tas = None
        self.rhs = None

        # OUTPUTS
        self.soil_temp = None
        self.emaxm = None
        self.tsoil = None
        self.photo = None
        self.aresp = None
        self.npp = None
        self.lai = None
        self.csoil = None
        self.inorg_n = None
        self.inorg_p = None
        self.sorbed_n = None
        self.sorbed_p = None
        self.snc = None
        self.hresp = None
        self.rcm = None
        self.f5 = None
        self.runom = None
        self.evapm = None
        self.wsoil = None
        self.swsoil = None

        #autothrophic respisration
        self.rm = None
        self.rg = None

        #carbon stocks
        self.cleaf = None
        self.cawood = None
        self.cfroot = None
       

        self.area = None
        self.wue = None
        self.cue = None
        self.cdef = None
        self.nmin = None
        self.pmin = None
        self.vcmax = None
        self.specific_la = None
        self.nupt = None
        self.pupt = None
        self.litter_l = None
        self.cwd = None
        self.litter_fr = None
        self.lnc = None
        self.storage_pool = None
        self.lim_status = None
        self.uptake_strategy = None
        self.carbon_costs = None
        self.height_pft = None

        # WATER POOLS
        # Water content for each soil layer
        self.wp_water_upper_mm = None  # mm
        self.wp_water_lower_mm = None  # mm
        # Saturation point
        self.wmax_mm = None  # mm

        # SOIL POOLS
        self.input_nut = None
        self.sp_available_p = None
        self.sp_available_n = None
        self.sp_so_n = None
        self.sp_in_n = None
        self.sp_so_p = None
        self.sp_in_p = None
        self.sp_csoil = None
        self.sp_snr = None
        self.sp_uptk_costs = None
        self.sp_organic_n = None
        self.sp_sorganic_n = None
        self.sp_organic_p = None
        self.sp_sorganic_p = None

        # CVEG POOLS
        self.vp_cleaf = None
        self.vp_croot = None
        self.vp_cwood = None
        self.vp_dcl = None
        self.vp_dca = None
        self.vp_dcf = None
        self.vp_ocp = None
        self.vp_wdl = None
        self.vp_sto = None
        self.vp_lsid = None

        # Hydraulics
        self.theta_sat = None
        self.psi_sat = None
        self.soil_texture = None

        #vegetation pools for alloc allom
            #vars in PLS scale
        self.vp_cleaf_allom  = None #leaf
        self.vp_cwood_allom  = None #aboveground wood tissues (sap + heart)
        self.vp_croot_allom  = None #fine roots
        self.vp_cheart_allom = None #heartwood
        self.vp_csap_allom   = None #sapwood
        self.vp_csto_alom    = None #storage
        self.vp_ocp_allom    = None #coefficient occupation

        #vegetation pools for alloc allom
            #vars in grid cell scale (CWM computed inside budget)
        #veg pools
        self.cleaf_allom  = None #leaf
        self.cwood_allom  = None #aboveground wood tissues (sap + heart)
        self.croot_allom  = None #fine roots
        self.cheart_allom = None #heartwood
        self.csap_allom   = None #sapwood
        self.csto_allom   = None #storage

        #deltas for each veg pools (used to growth respiration)
        self.vp_dcl_allom  = None #leaf
        self.vp_dcw_allom  = None #aboveground wood tissues (sap + heart)
        self.vp_dcr_allom  = None #fine roots
        self.vp_dcs_allom  = None #heartwood
        self.vp_dch_allom  = None #sapwood
        self.vp_dcst_allom = None #storage

        #processes
        self.npp_allom = None
        self.ph_allom  = None
        self.ar_allom  = None
        self.lai_allom  = None
        self.rm_allom  = None
        self.rg_allom  = None

    def _allocate_output_nosave(self, n):
        """allocate space for some tracked variables during spinup
        n: int NUmber of days being simulated"""

        self.runom = np.zeros(shape=(n,), order='F')
        self.nupt = np.zeros(shape=(2, n), order='F')
        self.pupt = np.zeros(shape=(3, n), order='F')
        self.litter_l = np.zeros(shape=(n,), order='F')
        self.cwd = np.zeros(shape=(n,), order='F')
        self.litter_fr = np.zeros(shape=(n,), order='F')
        self.lnc = np.zeros(shape=(6, n), order='F')
        self.storage_pool = np.zeros(shape=(3, n), order='F')
        self.ls = np.zeros(shape=(n,), order='F')

    def _allocate_output(self, n, npls=npls):
        """allocate space for the outputs
        n: int NUmber of days being simulated"""
        self.emaxm = []
        self.tsoil = []
        self.photo = np.zeros(shape=(n,), order='F')
        self.aresp = np.zeros(shape=(n,), order='F')
        self.npp = np.zeros(shape=(n,), order='F')
        self.lai = np.zeros(shape=(n,), order='F')
        self.csoil = np.zeros(shape=(4, n), order='F')
        self.inorg_n = np.zeros(shape=(n,), order='F')
        self.inorg_p = np.zeros(shape=(n,), order='F')
        self.sorbed_n = np.zeros(shape=(n,), order='F')
        self.sorbed_p = np.zeros(shape=(n,), order='F')
        self.snc = np.zeros(shape=(8, n), order='F')
        self.hresp = np.zeros(shape=(n,), order='F')
        self.rcm = np.zeros(shape=(n,), order='F')
        self.f5 = np.zeros(shape=(n,), order='F')
        self.runom = np.zeros(shape=(n,), order='F')
        self.evapm = np.zeros(shape=(n,), order='F')
        self.wsoil = np.zeros(shape=(n,), order='F')
        self.swsoil = np.zeros(shape=(n,), order='F')
        self.rm = np.zeros(shape=(n,), order='F')
        self.rg = np.zeros(shape=(n,), order='F')
        self.cleaf = np.zeros(shape=(n,), order='F')
        self.cawood = np.zeros(shape=(n,), order='F')
        self.cfroot = np.zeros(shape=(n,), order='F')
        self.wue = np.zeros(shape=(n,), order='F')
        self.cue = np.zeros(shape=(n,), order='F')
        self.cdef = np.zeros(shape=(n,), order='F')
        self.nmin = np.zeros(shape=(n,), order='F')
        self.pmin = np.zeros(shape=(n,), order='F')
        self.vcmax = np.zeros(shape=(n,), order='F')
        self.specific_la = np.zeros(shape=(n,), order='F')
        self.nupt = np.zeros(shape=(2, n), order='F')
        self.pupt = np.zeros(shape=(3, n), order='F')
        self.litter_l = np.zeros(shape=(n,), order='F')
        self.cwd = np.zeros(shape=(n,), order='F')
        self.litter_fr = np.zeros(shape=(n,), order='F')
        self.lnc = np.zeros(shape=(6, n), order='F')
        self.storage_pool = np.zeros(shape=(3, n), order='F')
        self.ls = np.zeros(shape=(n,), order='F')
        self.carbon_costs = np.zeros(shape=(n,), order='F')

        self.area = np.zeros(shape=(npls, n), order='F')
        self.lim_status = np.zeros(
            shape=(3, npls, n), dtype=np.dtype('int16'), order='F')
        self.uptake_strategy = np.zeros(
            shape=(2, npls, n), dtype=np.dtype('int32'), order='F')
        
    def _allocate_output_allom(self, n, npls = npls):
        """
            allocate space for the outputs using allometric constraints
            n: int number of days being simulated
        """
        self.emaxm = []
        self.tsoil = []

        self.ph_allom     = np.zeros(shape=(n,), order='F')
        self.ar_allom     = np.zeros(shape=(n,), order='F')
        self.npp_allom    = np.zeros(shape=(n,), order='F')
        self.lai_allom    = np.zeros(shape=(n,), order='F')

        self.rcm          = np.zeros(shape=(n,), order='F')
        self.f5           = np.zeros(shape=(n,), order='F')
        self.runom        = np.zeros(shape=(n,), order='F')
        self.evapm        = np.zeros(shape=(n,), order='F')
        self.wsoil        = np.zeros(shape=(n,), order='F')
        self.swsoil       = np.zeros(shape=(n,), order='F')

        self.rm_allom     = np.zeros(shape=(n,), order='F') 
        self.rg_allom     = np.zeros(shape=(n,), order='F')

        self.cleaf_allom  = np.zeros(shape=(n,), order='F')
        self.cwood_allom  = np.zeros(shape=(n,), order='F')
        self.croot_allom  = np.zeros(shape=(n,), order='F')
        self.csap_allom   = np.zeros(shape=(n,), order='F')
        self.cheart_allom = np.zeros(shape=(n,), order='F')
        self.csto_allom   = np.zeros(shape=(n,), order='F')

        self.wue = np.zeros(shape=(n,), order='F')

        self.dleaf_allom  = np.zeros(shape=(n,), order='F')
        self.dwood_allom  = np.zeros(shape=(n,), order='F')
        self.droot_allom  = np.zeros(shape=(n,), order='F')
        self.dsap_allom   = np.zeros(shape=(n,), order='F')
        self.dheart_allom = np.zeros(shape=(n,), order='F')
        self.dsto_allom   = np.zeros(shape=(n,), order='F')
        
        self.vcmax = np.zeros(shape=(n,), order='F')
        self.specific_la = np.zeros(shape=(n,), order='F')

        self.ls = np.zeros(shape=(n,), order='F')       
        
        self.area_allom = np.zeros(shape=(npls, n), order='F')

        #nutrient cycle (only filled when nutri_cycle is True)
        self.nupt = np.zeros(shape=(2, n), order='F')
        self.pupt = np.zeros(shape=(3, n), order='F')
        self.litter_l = np.zeros(shape=(n,), order='F')
        self.cwd = np.zeros(shape=(n,), order='F')
        self.litter_fr = np.zeros(shape=(n,), order='F')
        self.lnc = np.zeros(shape=(6, n), order='F')
        self.nsto_allom = np.zeros(shape=(n,), order='F')
        self.psto_allom = np.zeros(shape=(n,), order='F')
        self.carbon_costs = np.zeros(shape=(n,), order='F')
        self.hresp = np.zeros(shape=(n,), order='F')
        self.csoil = np.zeros(shape=(4, n), order='F')
        self.snc = np.zeros(shape=(8, n), order='F')
        self.inorg_n = np.zeros(shape=(n,), order='F')
        self.inorg_p = np.zeros(shape=(n,), order='F')
        self.sorbed_n = np.zeros(shape=(n,), order='F')
        self.sorbed_p = np.zeros(shape=(n,), order='F')
        self.nmin = np.zeros(shape=(n,), order='F')
        self.pmin = np.zeros(shape=(n,), order='F')
        self.lim_status_allom = np.zeros(
            shape=(3, npls, n), dtype=np.dtype('int16'), order='F')
        self.uptake_strategy = np.zeros(
            shape=(2, npls, n), dtype=np.dtype('int32'), order='F')

    def _flush_output(self, run_descr, index):
        """1 - Clean variables that receive outputs from the fortran subroutines
           2 - Fill self.outputs dict with filepaths of output data
           3 - Returns the output data to be writen

           runs_descr: str a name for the files
           index = tuple or list with the first and last values of the index time variable"""
        to_pickle = {}
        self.run_counter += 1
        if self.run_counter < 10:
            spiname = run_descr + "0" + str(self.run_counter) + out_ext
        else:
            spiname = run_descr + str(self.run_counter) + out_ext

        self.outputs[spiname] = os.path.join(self.out_dir, spiname)

        to_pickle = {'emaxm': np.array(self.emaxm),
                    "tsoil": np.array(self.tsoil),
                    "photo": self.photo,
                    "aresp": self.aresp,
                    'npp': self.npp,
                    'lai': self.lai,
                    'csoil': self.csoil,
                    'inorg_n': self.inorg_n,
                    'inorg_p': self.inorg_p,
                    'sorbed_n': self.sorbed_n,
                    'sorbed_p': self.sorbed_p,
                    'snc': self.snc,
                    'hresp': self.hresp,
                    'rcm': self.rcm,
                    'f5': self.f5,
                    'runom': self.runom,
                    'evapm': self.evapm,
                    'wsoil': self.wsoil,
                    'swsoil': self.swsoil,
                    'rm': self.rm,
                    'rg': self.rg,
                    'cleaf': self.cleaf,
                    'cawood': self.cawood,
                    'cfroot': self.cfroot,
                    'area': self.area,
                    'wue': self.wue,
                    'cue': self.cue,
                    'cdef': self.cdef,
                    'nmin': self.nmin,
                    'pmin': self.pmin,
                    'vcmax': self.vcmax,
                    'specific_la': self.specific_la,
                    'nupt': self.nupt,
                    'pupt': self.pupt,
                    'litter_l': self.litter_l,
                    'cwd': self.cwd,
                    'litter_fr': self.litter_fr,
                    'lnc': self.lnc,
                    'ls': self.ls,
                    'lim_status': self.lim_status,
                    'c_cost': self.carbon_costs,
                    'u_strat': self.uptake_strategy,
                    'storage_pool': self.storage_pool,
                    'calendar': self.calendar,    # Calendar name
                    'time_unit': self.time_unit,   # Time unit
                    'sind': index[0],
                    'eind': index[1]}
            
            
        # Flush attrs (clear outputs)
        self.emaxm = []
        self.tsoil = []
        self.photo = None
        self.aresp = None
        self.npp = None
        self.lai = None
        self.csoil = None
        self.inorg_n = None
        self.inorg_p = None
        self.sorbed_n = None
        self.sorbed_p = None
        self.snc = None
        self.hresp = None
        self.rcm = None
        self.f5 = None
        self.runom = None
        self.evapm = None
        self.wsoil = None
        self.swsoil = None
        self.rm = None
        self.rg = None
        self.cleaf = None
        self.cawood = None
        self.cfroot = None
        self.area = None
        self.wue = None
        self.cue = None
        self.cdef = None
        self.nmin = None
        self.pmin = None
        self.vcmax = None
        self.specific_la = None
        self.nupt = None
        self.pupt = None
        self.litter_l = None
        self.cwd = None
        self.litter_fr = None
        self.lnc = None
        self.storage_pool = None
        self.ls = None
        self.ls_id = None
        self.lim_status = None
        self.carbon_costs = None,
        self.uptake_strategy = None

        return to_pickle

    def _flush_output_allom(self, run_descr, index):
        """1 - Clean variables that receive outputs from the fortran subroutines
           2 - Fill self.outputs dict with filepaths of output data
           3 - Returns the output data to be writen

           runs_descr: str a name for the files
           index = tuple or list with the first and last values of the index time variable"""
        to_pickle = {}
        self.run_counter += 1
        if self.run_counter < 10:
            spiname = run_descr + "0" + str(self.run_counter) + out_ext
        else:
            spiname = run_descr + str(self.run_counter) + out_ext

        self.outputs[spiname] = os.path.join(self.out_dir, spiname)

        to_pickle = {'emaxm': np.array(self.emaxm),
                     'tsoil': np.array(self.tsoil),
                     'photo' : self.ph_allom,
                     'ar'    : self.ar_allom,
                     'npp'   : self.npp_allom,
                     'lai'   : self.lai_allom,
                     'rcm'   : self.rcm,
                     'f5'    : self.f5,
                     'runom' : self.runom,
                     'evapm' : self.evapm,
                     'wsoil' : self.wsoil,
                     'swsoil': self.swsoil,
                     'rm'    : self.rm_allom,      
                     'rg'    : self.rg_allom,
                     'cleaf'  : self.cleaf_allom,
                     'cawood' : self.cwood_allom,
                     'cfroot' : self.croot_allom,
                     'csap'  : self.csap_allom,
                     'cheart': self.cheart_allom,
                     'csto'  : self.csto_allom,
                     'wue'   : self.wue,
                     'area'  : self.area_allom,
                     'ls'    : self.ls,  
                     'nupt': self.nupt,
                     'pupt': self.pupt,
                     'litter_l': self.litter_l,
                     'cwd': self.cwd,
                     'litter_fr': self.litter_fr,
                     'lnc': self.lnc,
                     'nsto': self.nsto_allom,
                     'psto': self.psto_allom,
                     'c_cost': self.carbon_costs,
                     'hresp': self.hresp,
                     'csoil': self.csoil,
                     'snc': self.snc,
                     'inorg_n': self.inorg_n,
                     'inorg_p': self.inorg_p,
                     'sorbed_n': self.sorbed_n,
                     'sorbed_p': self.sorbed_p,
                     'nmin': self.nmin,
                     'pmin': self.pmin,
                     'lim_status': self.lim_status_allom,
                     'u_strat': self.uptake_strategy,
                     'calendar': self.calendar,
                     'time_unit': self.time_unit,   # Time unit
                     'sind': index[0],
                     'eind': index[1]}
            
            
        # Flush attrs (clear outputs)
        self.emaxm = []
        self.tsoil = []
        self.ph_allom     = None
        self.ar_allom     = None
        self.npp_allom    = None
        self.lai_allom    = None
        self.rcm          = None
        self.f5           = None
        self.runom        = None
        self.evapm        = None
        self.wsoil        = None
        self.swsoil       = None
        self.rm_allom     = None 
        self.rg_allom     = None
        self.cleaf_allom  = None
        self.cwood_allom  = None
        self.croot_allom  = None
        self.csap_allom   = None
        self.cheart_allom = None
        self.csto_allom   = None
        self.wue          = None
        self.area_allom   = None
        self.ls           = None 
        self.nupt         = None
        self.pupt         = None
        self.litter_l     = None
        self.cwd          = None
        self.litter_fr    = None
        self.lnc          = None
        self.nsto_allom   = None
        self.psto_allom   = None
        self.carbon_costs = None
        self.hresp        = None
        self.csoil        = None
        self.snc          = None
        self.inorg_n      = None
        self.inorg_p      = None
        self.sorbed_n     = None
        self.sorbed_p     = None
        self.nmin         = None
        self.pmin         = None
        self.lim_status_allom = None
        self.uptake_strategy  = None
       
        return to_pickle

    def _save_output(self, data_obj):
        """Compress and save output data
        data_object: dict; the dict returned from _flush_output"""
        if self.run_counter < 10:
            fpath = "spin{}{}{}".format(0, self.run_counter, out_ext)
        else:
            fpath = "spin{}{}".format(self.run_counter, out_ext)
        with open(self.outputs[fpath], 'wb') as fh:
            dump(data_obj, fh, compress=('zlib', 3), protocol=4)
        self.flush_data = 0

    def init_caete_dyn(self, input_fpath, stime_i, co2, pls_table, tsoil, ssoil, hsoil):
        """ PREPARE A GRIDCELL TO RUN
            input_fpath:(str or pathlib.Path) path to Files with climate and soil data
            co2: (list) a alist (association list) with yearly cCO2 ATM data(yyyy\t[CO2]\n)
            pls_table: np.ndarray with functional traits of a set of PLant life strategies
        """

        assert self.filled == False, "already done" #assert verify if a condition is true
        self.input_fpath = Path(os.path.join(input_fpath, self.input_fname))
        assert self.input_fpath.exists()

        with bz2.BZ2File(self.input_fpath, mode='r') as fh:
            self.data = pkl.load(fh)

        os.makedirs(self.out_dir, exist_ok=True)
        self.flush_data = 0

        #CLIMATIC DATA
        self.pr = self.data['pr']
        self.pr = self.pr.astype(np.float64)
        self.ps = self.data['ps']
        self.rsds = self.data['rsds']
        self.tas = self.data['tas']
        self.rhs = self.data['hurs']

        # SOIL AND NUTRIENTS
        self.input_nut = []
        self.nutlist = ['tn', 'tp', 'ap', 'ip', 'op'] #[total N, total P, available P, inorganic P, organic P]
        for nut in self.nutlist:
            self.input_nut.append(self.data[nut])
        self.soil_dict = dict(zip(self.nutlist, self.input_nut))
        self.data = None

        # TIME
        self.stime = copy.deepcopy(stime_i)
        self.calendar = self.stime['calendar']
        self.time_index = self.stime['time_index']
        self.time_unit = self.stime['units']
        self.ssize = self.time_index.size
        self.sind = int(self.time_index[0])
        self.eind = int(self.time_index[-1])
        self.start_date = cftime.num2date(
            self.time_index[0], self.time_unit, calendar=self.calendar)
        self.end_date = cftime.num2date(
            self.time_index[-1], self.time_unit, calendar=self.calendar)

        # OTHER INPUTS
        self.pls_table = copy.deepcopy(pls_table)
        self.neighbours = neighbours_index(self.pos, mask)
        self.soil_temp = st.soil_temp_sub(self.tas[:1095] - 273.15)

        # Prepare co2 inputs (we have annually means)
        self.co2_data = copy.deepcopy(co2)

        self.tsoil = []
        self.emaxm = []

        # STATE
        # Water
        ws1 = tsoil[0][self.y, self.x].copy()
        fc1 = tsoil[1][self.y, self.x].copy()
        wp1 = tsoil[2][self.y, self.x].copy()

        ws2 = ssoil[0][self.y, self.x].copy()
        fc2 = ssoil[1][self.y, self.x].copy()
        wp2 = ssoil[2][self.y, self.x].copy()

        self.swp = soil_water(ws1, ws2, fc1, fc2, wp1, wp2)
        self.wp_water_upper_mm = self.swp.w1
        self.wp_water_lower_mm = self.swp.w2
        self.wmax_mm = np.float64(self.swp.w1_max + self.swp.w2_max)

        self.theta_sat = hsoil[0][self.y, self.x].copy()
        self.psi_sat = hsoil[1][self.y, self.x].copy()
        self.soil_texture = hsoil[2][self.y, self.x].copy()

        # Biomass 
            #Initial value for biomass
        self.vp_cleaf = np.zeros(shape=(npls,), order='F') + 1.0
        self.vp_croot = np.zeros(shape=(npls,), order='F') + 1.0
        self.vp_cwood = np.zeros(shape=(npls,), order='F') + 0.1
        self.vp_cwood[pls_table[6,:] == 0.0] = 0.0
       

        #Initial value for biomass for alloc_allom
        #for trees
        # Seedling-scale pools (kgC/m2), same order of magnitude as the
        # classic (non-allom) scheme's cwood=0.1 seed. The previous values
        # (heart=80, sap=20, sto=15 -> >115 kgC/m2 of wood+reserve on day 1,
        # against ~1 kgC/m2 of leaf) put every woody PLS's maintenance
        # respiration far above what its initial leaf area could ever
        # photosynthesize, driving persistent negative NPP that triggered
        # alloc3's starvation rule and collapsed biomass from the very start.
        self.vp_cleaf_allom = np.zeros(shape=(npls,), order='F') + 1.0
        self.vp_croot_allom = np.zeros(shape=(npls,), order='F') + 0.8
        self.vp_csap_allom = np.zeros(shape=(npls,), order='F') + 0.1
        self.vp_cheart_allom = np.zeros(shape=(npls,), order='F') + 0.0
        self.vp_csto_allom = np.zeros(shape=(npls,), order='F') + 0.1
        self.vp_cwood_allom = np.zeros(shape=(npls,), order='F') + self.vp_csap_allom + self.vp_cheart_allom

        #for grasses
        self.vp_cwood_allom[self.pls_table[6, :] == 0.0]  = 0.0
        self.vp_cheart_allom[self.pls_table[6, :] == 0.0] = 0.0
        self.vp_csap_allom[self.pls_table[6, :] == 0.0]   = 0.0

        # self.vp_cleaf, self.vp_croot, self.vp_cwood = m.spinup2(
        #     1.0, self.pls_table)

        #a, b, c, d are the outputs from pft_area_frac function (ocp_coeffs, ocp_wood, run_pls, c_to_soil)
        ocp_coeffs, b, c, d = m.pft_area_frac(
            self.vp_cleaf, self.vp_croot, self.vp_cwood, self.pls_table[6, :])
        
        
        self.vp_lsid = np.where(ocp_coeffs > 0.0)[0]
        self.ls = self.vp_lsid.size
        self.vp_dcl = np.zeros(shape=(npls,), order='F')
        self.vp_dca = np.zeros(shape=(npls,), order='F')
        self.vp_dcf = np.zeros(shape=(npls,), order='F')
        self.vp_ocp = np.zeros(shape=(npls,), order='F')
        self.vp_sto = np.zeros(shape=(3, npls), order='F')

        # # # SOIL
        self.sp_csoil = np.zeros(shape=(4,), order='F') + 1.0
        self.sp_snc = np.zeros(shape=(8,), order='F') + 0.1
        self.sp_available_p = self.soil_dict['ap']
        self.sp_available_n = 0.2 * self.soil_dict['tn']
        self.sp_in_n = 0.4 * self.soil_dict['tn']
        self.sp_so_n = 0.2 * self.soil_dict['tn']
        self.sp_so_p = self.soil_dict['tp'] - sum(self.input_nut[2:])
        self.sp_in_p = self.soil_dict['ip']
        self.sp_uptk_costs = np.zeros(npls, order='F')
        self.sp_organic_n = 0.1 * self.soil_dict['tn']
        self.sp_sorganic_n = 0.1 * self.soil_dict['tn']
        self.sp_organic_p = 0.5 * self.soil_dict['op']
        self.sp_sorganic_p = self.soil_dict['op'] - self.sp_organic_p

        #delta veg for alloc_allom
        self.vp_dcl_allom = np.zeros(shape=(npls,), order='F')
        self.vp_dcw_allom = np.zeros(shape=(npls,), order='F')
        self.vp_dcr_allom = np.zeros(shape=(npls,), order='F')
        self.vp_dcs_allom = np.zeros(shape=(npls,), order='F')
        self.vp_dch_allom = np.zeros(shape=(npls,), order='F')
        self.vp_dcst_allom = np.zeros(shape=(npls,), order='F')
        self.vp_ocp_allom = np.zeros(shape=(npls,), order='F')

        #N/P reserve (g m-2) and C costs of nutrient uptake (g m-2) for alloc_allom
        self.vp_nsto_allom = np.zeros(shape=(npls,), order='F')
        self.vp_psto_allom = np.zeros(shape=(npls,), order='F')
        self.sp_uptk_costs_allom = np.zeros(shape=(npls,), order='F')

        self.outputs = dict()
        self.filled = True
        gc.collect()
        return None

    # Início funções RECRUTAMENTO
    def _select_recruits(self, recruit_frac=1, rng=None):
        """Sorteia, entre as PLS MORTAS do banco de plântulas (self.seedlings_bank), quais serão recrutadas.

        recruit_frac : fração (0-1) das PLS mortas do banco recrutada no evento -> 100% por padrão
        rng          : np.random.Generator (passe uma semente para reprodutibilidade)

        Retorna array ordenado de índices das PLS a serem recrutadas (0..npls-1).
        """
        rng = np.random.default_rng() if rng is None else rng 
        dead_pls = np.setdiff1d(self.seedlings_bank, self.vp_lsid) #i.e., PLS no banco e fora de vp_lsid (i.e., as recrutáveis)
        n_recruit = int(round(recruit_frac * dead_pls.size))       #número de PLS a serem recrutadas
        if n_recruit < 1:
            return np.array([], dtype=int)                         #uma array vazia
        return np.sort(rng.choice(dead_pls, size=n_recruit, replace=False))

    def _seedling_carbon(self, recruits, seedling_c=None):
        """C total (kgC/m2) que será injetado nos recrutas (C_in).

        recruits   : array retornado de select_recruits, com índices das PLS a serem recrutadas
        seedling_c : dicionário com valores de C a serem injetados em cada pool da PLS

        Soma, para cada recruta, cleaf + croot + csto + (csap + cheart se lenhosa).
        Retorna a quantidade de C total que inject_seedlings vai adicionar aos pools
        e que plan_withdrawal vai retirar das PLS pré-existentes.
        """
        sc = SEEDLING_C if seedling_c is None else seedling_c
        if recruits.size == 0:
            return 0.0
        woody = self.pls_table[6, recruits] > 0.0               #máscara booleana para PLS lenhosas                           
        per_recruit = (sc["cleaf"] + sc["croot"] + sc["csto"]   #array com valor total de C de cada PLS recrutada
                   + np.where(woody, sc["csap"] + sc["cheart"], 0.0))
        return float(per_recruit.sum())

    def _withdrawal_weights(self, donors, proportional=True):
        """Pesos normalizados de cada doadora na retirada de C.

        donors       : índices das PLS doadoras elegíveis
        proportional : True     -> peso_i = ocp_i/ soma(ocp_j)    -> remoção de C diretamente proporcional à ocupação 
                       False    -> peso_i = (1 - ocp_i) / soma(1 - ocp_j)-> remoção de C inversamente proporcional à ocupação

        Retorna array com pesos normalizados das PLS doadoras (i.e., proporcionais à soma dos coeficientes de ocupação das PLS elegíveis)
        """
        ocp_full = np.zeros(npls)                     
        ocp_full[self.vp_lsid] = self.vp_ocp_allom    # ocupação do dia anterior, inflada
        o = ocp_full[donors]                          #array com os coeficientes de ocupação das PLS doadoras
        raw = o if proportional else 1.0 - o          #array com os próprios coeficientes de ocupação ou o seu inverso, dependendo do modo escolhido
        raw = np.clip(raw, 0.0, None)                 #proteção contra ocp levemente > 1 por arredondamento
        total = raw.sum()                             #resultado da soma dos coeficientes de ocupação das PLS doadoras
        if total <= 0.0:                              #caso especial que pode ocorrer se removal_mode é False, quando há só uma doadora
            return np.full(donors.size, 1.0 / donors.size)
        return raw / total                            

    #lembrar que, em run_caete_allom, preciso criar o dicionário POOLS
    def _plan_withdrawal(self, pools, c_in, proportional=True):
        """Calcula qual e quanto cada PLS pré-existente doa, sem alterar os pools.

        Implementa a verificação de sobrevivência: doadoras cujas folhas e raízes
        ficariam abaixo de cmin (e, portanto, morreriam) são excluídas e C_in é redistribuído entre as demais,
        repetindo até não haver violações (o laço termina porque a cada volta pelo
        menos uma doadora sai do conjunto).

        pools      : dict com os arrays inflados {"cleaf", "croot", "csap", 
                    "cheart", "csto", "cwood"}
        c_in        : C total a ser retirado das PLS doadoras, retornado de seedling_carbon
        proportional : True     -> peso_i = ocp_i/ soma(ocp_j)    -> remoção de C diretamente proporcional à ocupação 
                       False    -> peso_i = (1 - ocp_i) / soma(1 - ocp_j)-> remoção de C inversamente proporcional à ocupação

        Retorna um dict com
            donors   : índices das PLS que efetivamente doam
            frac     : fração f_i retirada de cada pool de cada doadora (alinhada a donors)
            removed  : C retirado de cada doadora, r_i (alinhado a donors)
            excluded : índices das PLS excluídas pela verificação de cmin
        ou None se não há doadora possível (evento deve ser cancelado).
    """
        eligible = np.asarray(self.vp_lsid, dtype=int).copy() #começa com todas as PLS existentes no passo de tempo anterior
        excluded = []
        if c_in <= 0.0:                                 #se não há C a retirar, a função devolve um plano vazio
            return dict(donors=np.array([], dtype=int), frac=np.array([]),
                        removed=np.array([]), excluded=np.array([], dtype=int))
        #o laço para testar quais PLS podem ser de fato doadoras -> executado até que existam PLS que possam doar
        while eligible.size > 0:  
            w = self._withdrawal_weights(eligible, proportional)
            r = c_in * w                                                    #array com C que cada doadora deve pagar durante a doação
            ctot = sum(pools[k][eligible] for k in DONOR_POOLS)             #array com C total (5 compartimentos - cleaf, croot, csto, csap, cheart) que cada doadora tem no passo de tempo atual
            with np.errstate(divide="ignore", invalid="ignore"):            #se uma PLS tiver ctot = 0, a divisão daria erro. np.inf marca essa PLS como incapaz de pagar, e ela é excluída
                f = np.where(ctot > 0.0, r / ctot, np.inf)                  #array com fração do C que cada PLS vai perder (carbono total que a PLS deve pagar/C total atual da PLS)
            leaf, root = pools["cleaf"][eligible], pools["croot"][eligible] #pega, nos arrays inflados, os valores de folha e raiz só das PLS elegíveis, na ordem de eligible                                                                 
            #duas condições, avaliadas para cada PLS, com base na biomassa após a potencial retirada de C
            #& (do NumPy) garante que as duas condições sejam verificadas para retornar True (ou seja, o resultado é um array booleano)
            dies = (leaf * (1.0 - f) < CMIN) & (root * (1.0 - f) < CMIN)    #raiz e folha cruzariam o limiar de cmin e a PLS seria considerada morta na proxima chamada do Fortran
            #retorna array booleano, com base se uma OU (|) outra condição for atendida
            bad = (f >= 1.0) & dies                                         #f >= 1 -> doaria todo (ou mais que todo) o seu C
            #bad.any() é True se houver pelo menos um True no array. if not bad.any(), se nehuma PLS violou nada (array com apenas FALSE)
            if not bad.any():
                return dict(donors=eligible, frac=f, removed=r,
                            excluded=np.array(sorted(excluded), dtype=int))#se o loop terminar na primeira iteração (i.e., todas as PLS são viáveis), em excluded haverá uma array vazia
            #se o loop chega aqui, algum PLS violou as condições
            excluded.extend(eligible[bad].tolist())                        #essas PLS não doam nada...
            #~ inverte a máscara booleana bad, então eligible fica só com as PLS que não violaram as condições
            eligible = eligible[~bad]                                      #eligible menor retorna ao topo do loop while
                                                                           #w, r, f são recalculados para as PLS que passaram nos testes, mas usando o mesmo valor de c_in (i.e., redistribuição de C)
        #se todas as PLS forem excluidas, não há quem pague c_in e a função retorna None -> recruitment_step cancela o evento de recrutamento
        return None
    
    def _withdraw_carbon(self, pools, plan):
        """Aplica a retirada planejada de C nos arrays INFLADOS, IN-PLACE.

        pools : dict com os arrays inflados {"cleaf", "croot", "csap", 
                    "cheart", "csto", "cwood"}
        plan : dicionário retornado de plan_withdrawal
    
        Cada um dos 5 pools da doadora i é multiplicado por (1 - f_i): a mesma
        proporção sai de todos os pools. cwood é recalculado como csap + cheart.
        Retorna o proprio dicionario pools com as arrays infladas atualizadas para as PLS doadoras
        """
        d, f = plan["donors"], plan["frac"]
        #se não há doadores, os arrays inflados dos pools de C permanecem inalterados
        if d.size == 0:
            return pools
        #retirada de C de cada pool para todas as PLS doadoras (com exceção de cwood)
        for k in DONOR_POOLS:
            pools[k][d] *= (1.0 - f)
        #atualização de cwood
        pools["cwood"][d] = pools["csap"][d] + pools["cheart"][d]
        return pools

    def _inject_seedlings(self, pools, recruits, seedling_c=None):
        """Injeta carbono de plântula nos arrays INFLADOS (tamanho npls), IN-PLACE.

        pools: dict com os arrays inflados {"cleaf", "croot", "csap", 
                    "cheart", "csto", "cwood"}
        recruits   : array retornado de select_recruits, com índices das PLS a serem recrutadas
        seedling_c : dicionário com valores de C a serem injetados em cada pool da PLS

        Cada um dos 5 pools de cada recruta é atualizado com base nos valores iniciais mínimos de C
        cwood é recalculado como csap + cheart.
        Retorna o proprio dicionario pools com as arrays infladas atualizadas para as PLS doadoras
        """
        sc = SEEDLING_C if seedling_c is None else seedling_c
        assert sc["cleaf"] >= CMIN or sc["croot"] >= CMIN, "plântula abaixo de cmin morreria"  #verificando se os valores iniciais de C escolhidos para folhas e raízes são maiores do que a quantidade mínima para sobrevivência
                                                                                               #se estiverem abaixo, a execução é encerrada
        if recruits.size == 0:
            return pools
        # máscara de lenhosas (máscara booleana -> True/False), ALINHADA a `recruits` (tamanho = recruits.size). E não vp_lsid.size, como ocorre durante a repopulação do spin-up
        woody = self.pls_table[6, recruits] > 0.0

        pools["cleaf"][recruits] += sc["cleaf"]
        pools["croot"][recruits] += sc["croot"]
        pools["csto"][recruits] += sc["csto"]
        pools["csap"][recruits] += np.where(woody, sc["csap"], 0.0)                              #adiciona 0.1 para PLS lenhosas e 0.0 para não lenhosas
        pools["cheart"][recruits] += np.where(woody, sc["cheart"], 0.0)                          #adiciona 0 para PLS lenhosas e não-lenhosas 
        pools["cwood"][recruits] = pools["csap"][recruits] + pools["cheart"][recruits]
        return pools

    def recruitment(self, pools, recruit_frac=1, seedling_c=None, proportional=True, rng=None):
        """
        Chamar uma vez por dia, entre o inflar e a chamada ao Fortran.
        É a execução do processo de recrutamento propriamente dito

        pools        : dict com os arrays inflados {"cleaf", "croot", "csap", 
                    "cheart", "csto", "cwood"}
        recruit_frac : fração de PLS recrutáveis que são selecionadas (0-1)
        seedlin_c    : dicionário com valores iniciais de C de cada compartimento das PLS
        proportional : True     -> peso_i = ocp_i/ soma(ocp_j)    -> remoção de C diretamente proporcional à ocupação 
                       False    -> peso_i = (1 - ocp_i) / soma(1 - ocp_j)-> remoção de C inversamente proporcional à ocupação
        
        Modifica os arrays de `pools` in-place quando há evento: primeiro retira C das
        PLS pré-existentes, depois injeta exatamente a mesma quantidade nos recrutas.

        Retorna (recruits, info), em que info é um dict com
        c_in      : C injetado nos recrutas (kgC/m2)
        c_out     : C retirado das pré-existentes (kgC/m2) -> igual a c_in
        donors    : PLS que doaram C
        excluded  : PLS excluídas da doação pelas verificações de plan_withdrawal
        cancelled : True se o evento foi cancelado por falta de doadoras
        """
        info = dict(c_in=0.0, c_out=0.0, donors=np.array([], dtype=int),
                        excluded=np.array([], dtype=int), cancelled=False)

        recruits = self._select_recruits(recruit_frac, rng)
        if recruits.size == 0:                      #se não há recrutas, nada muda
            return recruits, info

        # quanto C entra e de quais PLS pré-existentes ele sai
        c_in = self._seedling_carbon(recruits, seedling_c)
        plan = self._plan_withdrawal(pools, c_in, proportional)
        if plan is None:                            #nenhuma PLS doadora elegível
            info.update(c_in=0.0, cancelled=True)
            return np.array([], dtype=int), info
        
        # retirada de C das PLS pré-existentes seguida da injeção de C para os recrutas
        self._withdraw_carbon(pools, plan)
        self._inject_seedlings(pools, recruits, seedling_c)

        info.update(c_in=c_in, c_out=float(plan["removed"].sum()),
                    donors=plan["donors"], excluded=plan["excluded"])
        return recruits, info    
    #Fim funções RECRUTAMENTO

    def clean_run(self, dump_folder, save_id):
        abort = False
        mem = str(self.out_dir)
        self.out_dir = Path(
            "../outputs/{}/gridcell{}/".format(dump_folder, self.xyname)).resolve()
        try:
            os.makedirs(str(self.out_dir), exist_ok=False)
        except FileExistsError:
            abort = True
            print(
                f"Folder {dump_folder} already exists. You cannot orerwrite its contents")
        finally:
            assert self.out_dir.exists(), f"Failed to create {self.out_dir}"

        if abort:
            print("ABORTING")
            self.out_dir = Path(mem)
            print(
                f"Returning the original grd_{self.xyname}.out_dir to {self.out_dir}")
            raise RuntimeError

        self.realized_runs.append((save_id, self.outputs.copy()))
        self.outputs = {}
        self.run_counter = 0
        self.experiments += 1

    def change_clim_input(self, input_fpath, stime_i, co2): 
        #used in taske5_caete.py for climate experiments
        self.input_fpath = Path(os.path.join(input_fpath, self.input_fname))
        assert self.input_fpath.exists()

        with bz2.BZ2File(self.input_fpath, mode='r') as fh:
            self.data = pkl.load(fh)

        self.flush_data = 0

        self.pr = self.data['pr']
        self.pr = self.pr.astype(np.float64)
        self.ps = self.data['ps']
        self.rsds = self.data['rsds']
        self.tas = self.data['tas']
        self.rhs = self.data['hurs']

        # SOIL AND NUTRIENTS
        self.input_nut = []
        self.nutlist = ['tn', 'tp', 'ap', 'ip', 'op']
        for nut in self.nutlist:
            self.input_nut.append(self.data[nut])
        self.soil_dict = dict(zip(self.nutlist, self.input_nut))
        self.data = None

        # TIME
        self.stime = copy.deepcopy(stime_i)
        self.calendar = self.stime['calendar']
        self.time_index = self.stime['time_index']
        self.time_unit = self.stime['units']
        self.ssize = self.time_index.size
        self.sind = int(self.time_index[0])
        self.eind = int(self.time_index[-1])
        self.start_date = cftime.num2date(
            self.time_index[0], self.time_unit, calendar=self.calendar)
        self.end_date = cftime.num2date(
            self.time_index[-1], self.time_unit, calendar=self.calendar)

        # Prepare co2 inputs (we have annually means)
        self.co2_data = copy.deepcopy(co2)

        return None

    def run_caete(self,
                  start_date,
                  end_date,
                  spinup=0,
                  fix_co2=None,
                  save=True,
                  nutri_cycle=True,
                  afex=False,
                  light_competition=True):
        """ start_date [str]   "yyyymmdd" Start model execution

            end_date   [str]   "yyyymmdd" End model execution

            spinup     [int]   Number of repetitions in spinup. 0 for no spinup

            fix_co2    [Float] Fixed value for ATM [CO2]
                       [int]   Fixed value for ATM [CO2]
                       [str]   "yyyy" Corresponding year of an ATM [CO2]

            This function run the fortran subroutines and manage data flux. It
            is the proper CAETÊ-DVM execution in the start_date - end_date period
        """
   
        assert self.filled, "The gridcell has no input data"
        assert not fix_co2 or type(
            fix_co2) == str or fix_co2 > 0, "A fixed value for ATM[CO2] must be a positive number greater than zero or a proper string "
        ABORT = 0
        if self.plot is True:
            splitter = ","
        else:
            splitter = "\t"
    
        def find_co2(year):
            for i in self.co2_data:
                if int(i.split(splitter)[0]) == year:
                    return float(i.split(splitter)[1].strip())
    
        def find_index(start, end):
            result = []
            num = np.arange(self.ssize)
            ind = np.arange(self.sind, self.eind + 1)
            for r, i in zip(num, ind):
                if i == start:
                    result.append(r)
            for r, i in zip(num, ind):
                if i == end:
                    result.append(r)
            return result
 
        # Define start and end dates (read actual arguments)
        start = cftime.real_datetime(int(start_date[:4]), int(
            start_date[4:6]), int(start_date[6:]))
        end = cftime.real_datetime(int(end_date[:4]), int(
            end_date[4:6]), int(end_date[6:]))
        # Check dates sanity
        assert start < end, "start > end"
        assert start >= self.start_date
        assert end <= self.end_date
  
        # Define time index
        start_index = int(cftime.date2num(
            start, self.time_unit, self.calendar))
        end_index = int(cftime.date2num(end, self.time_unit, self.calendar))
    
        lb, hb = find_index(start_index, end_index)
        steps = np.arange(lb, hb + 1)
        day_indexes = np.arange(start_index, end_index + 1)
        spin = 1 if spinup == 0 else spinup
   
        # Catch climatic input and make conversions
        temp = self.tas[lb: hb + 1] - 273.15  # ! K to °C
        prec = self.pr[lb: hb + 1] * 86400  # kg m-2 s-1 to  mm/day
        # transforamando de Pascal pra mbar (hPa)
        p_atm = self.ps[lb: hb + 1] * 0.01
        # W m-2 to mol m-2 s-1 ! 0.5 converts RSDS to PAR
        ipar = self.rsds[lb: hb + 1] * 0.5 / 2.18e5
        ru = self.rhs[lb: hb + 1] / 100.0
   
        year0 = start.year
        co2 = find_co2(year0)
        count_days = start.dayofyr - 2
        loop = 0
        next_year = 0.0
    
        fix_co2_p = False
        if fix_co2 is None:
            fix_co2_p = False
        elif type(fix_co2) == int or type(fix_co2) == float:
            co2 = fix_co2
            fix_co2_p = True
        elif type(fix_co2) == str:
            assert type(int(
                fix_co2)) == int, "The string(\"yyyy\") for the fix_co2 argument must be an year between 1901-2016"
            co2 = find_co2(int(fix_co2))
            fix_co2_p = True

            # Set light competition flag in Fortran module
            gp.light_comp = 1 if light_competition else 0

        for s in range(spin): #função de recrutamento entra nesse loop
            
            if ABORT:
                pID = os.getpid()
                print(f'Closed process PID = {pID}\nGRD = {self.plot_name}\nCOORD = {self.pos}')
                break
            
            if save:
                self._allocate_output(steps.size)
                self.save = True
            else:
                self._allocate_output_nosave(steps.size)
                self.save = False
            
            for step in range(steps.size): #make the loop for the size of array (number of days to be simulated)
                # print('STEP', step)
                #both
                if fix_co2_p:
                    pass
                else:
                    loop += 1
                    count_days += 1
                    # CAST CO2 ATM CONCENTRATION
                    days = 366 if m.leap(year0) == 1 else 365
                    if count_days == days:
                        count_days = 0
                        year0 = cftime.num2date(day_indexes[step],
                                                self.time_unit, self.calendar).year
                        co2 = find_co2(year0)
                        next_year = (find_co2(year0 + 1) - co2) / days

                    elif loop == 1 and count_days < days:
                        year0 = start.year
                        next_year = (find_co2(year0 + 1) - co2) / \
                            (days - count_days)

                    co2 += next_year

                #both
                # Update soil temperature (used in maintenance respiration)
                self.soil_temp = st.soil_temp(self.soil_temp, temp[step])

                # AFEX
                #only nutri cycle
                if count_days == 364 and afex and nutri_cycle:
                    with open("afex.cfg", 'r') as afex_cfg:
                        afex_exp = afex_cfg.readlines()
                    afex_exp = afex_exp[0].strip()
                    if afex_exp == 'N':
                        # (12.5 g m-2 y-1 == 125 kg ha-1 y-1)
                        self.sp_available_n += 12.5
                    elif afex_exp == 'P':
                        # (5 g m-2 y-1 == 50 kg ha-1 y-1)
                        self.sp_available_p += 5.0
                    elif afex_exp == 'NP':
                        self.sp_available_n += 12.5
                        self.sp_available_p += 5.0

                # INFLATe VARS
                    #Initialize with zero to be fullfilled with data when the running occurs
                sto   = np.zeros(shape=(3, npls), order='F')
                cleaf = np.zeros(npls, order='F')
                cwood = np.zeros(npls, order='F')
                croot = np.zeros(npls, order='F')
                dcl   = np.zeros(npls, order='F')
                dca   = np.zeros(npls, order='F')
                dcf   = np.zeros(npls, order='F')
                uptk_costs = np.zeros(npls, order='F')

                # No light competition during soil spinup
                gp.light_comp = 0

                sto[0, self.vp_lsid] = self.vp_sto[0, :]
                sto[1, self.vp_lsid] = self.vp_sto[1, :]
                sto[2, self.vp_lsid] = self.vp_sto[2, :]
                
                # Just Check the integrity of the data
                assert self.vp_lsid.size == self.vp_cleaf.size, 'different array sizes'

                c = 0 #In each iteration of the loop, the value of c is incremented
                        #allowing access to the elements of the other lists or arrays in the next iteration.
                
                #Only for alive PLSs:
                    #in the following loop cleaf will retain the values of vp_cleaf in each
                    #indicated index
                for n in self.vp_lsid:
                    cleaf[n] = self.vp_cleaf[c]
                    cwood[n] = self.vp_cwood[c]
                    croot[n] = self.vp_croot[c]
                    dcl[n]   = self.vp_dcl[c]
                    dca[n]   = self.vp_dca[c]
                    dcf[n]   = self.vp_dcf[c]
                    uptk_costs[n] = self.sp_uptk_costs[c]
                    c += 1
                ton = self.sp_organic_n #+ self.sp_sorganic_n
                top = self.sp_organic_p #+ self.sp_sorganic_p

                out = model.daily_budget(self.pls_table, self.wp_water_upper_mm, self.wp_water_lower_mm,
                                     self.soil_temp, temp[step], p_atm[step],
                                     ipar[step], ru[step], self.sp_available_n, self.sp_available_p,
                                     ton, top, self.sp_organic_p, co2, sto, cleaf, cwood, croot,
                                     dcl, dca, dcf, uptk_costs, self.wmax_mm)
                
                # del sto, cleaf, cwood, croot, dcl, dca, dcf, uptk_costs
                # Create a dict with the function output
                daily_output = catch_out_budget(out)

                self.vp_lsid = np.where(daily_output['ocpavg'] > 0.0)[0]
                self.vp_ocp = daily_output['ocpavg'][self.vp_lsid]
                self.ls[step] = self.vp_lsid.size

                
                #no living PLS

                #when there is no need to save (spinup)
                if self.vp_lsid.size < 1 and not save:
                    self.vp_lsid = np.sort(
                        np.array(
                            rd.sample(list(np.arange(gp.npls)), int(gp.npls - 5))))
                    rwarn(
                        f"Gridcell {self.xyname} has no living Plant Life Strategies - Re-populating")
                    # REPOPULATE]
                    # UPDATE vegetation pools
                    self.vp_cleaf = np.zeros(shape=(self.vp_lsid.size,)) + 1.0
                    self.vp_cwood = np.zeros(shape=(self.vp_lsid.size,))
                    self.vp_croot = np.zeros(shape=(self.vp_lsid.size,)) + 1.0
                    awood = self.pls_table[6, :]
                    for i0, i in enumerate(self.vp_lsid):
                        if awood[i] > 0.0:
                            self.vp_cwood[i0] = 0.1

                    self.vp_dcl = np.zeros(shape=(self.vp_lsid.size,))
                    self.vp_dca = np.zeros(shape=(self.vp_lsid.size,))
                    self.vp_dcf = np.zeros(shape=(self.vp_lsid.size,))
                    self.vp_sto = np.zeros(shape=(3, self.vp_lsid.size))
                    self.sp_uptk_costs = np.zeros(shape=(self.vp_lsid.size,))

                    self.vp_ocp = np.zeros(shape=(self.vp_lsid.size,))
                    del awood
                    self.ls[step] = self.vp_lsid.size
                
                #when save is true
                else:
                    
                    #when there is no living PLSs ABORT
                    if self.vp_lsid.size < 1:
                        ABORT = 1
                        rwarn(f"Gridcell {self.xyname} has"  + \
                               " no living Plant Life Strategies")
                        
                    #when THERE IS living PLSs
                    # UPDATE vegetation pools
                    self.vp_cleaf = daily_output['cleafavg_pft'][self.vp_lsid]
                    self.vp_cwood = daily_output['cawoodavg_pft'][self.vp_lsid]
                    self.vp_croot = daily_output['cfrootavg_pft'][self.vp_lsid]
                    self.vp_dcl   = daily_output['delta_cveg'][0][self.vp_lsid]
                    self.vp_dca   = daily_output['delta_cveg'][1][self.vp_lsid]
                    self.vp_dcf   = daily_output['delta_cveg'][2][self.vp_lsid]
                    self.vp_sto   = daily_output['stodbg'][:, self.vp_lsid]
                    self.sp_uptk_costs = daily_output['npp2pay'][self.vp_lsid]

                # UPDATE STATE VARIABLES
                # WATER CWM
                self.runom[step] = self.swp._update_pool(
                    prec[step], daily_output['evavg'])
                self.swp.w1 = np.float64(
                    0.0) if self.swp.w1 < 0.0 else self.swp.w1
                self.swp.w2 = np.float64(
                    0.0) if self.swp.w2 < 0.0 else self.swp.w2
                self.wp_water_upper_mm = self.swp.w1
                self.wp_water_lower_mm = self.swp.w2

                # Plant uptake and Carbon costs of nutrient uptake
                self.nupt[:, step] = daily_output['nupt']
                self.pupt[:, step] = daily_output['pupt']
                
                # CWM of STORAGE_POOL
                for i in range(3):
                    self.storage_pool[i, step] = np.sum(
                        self.vp_ocp * self.vp_sto[i])

                # OUTPUTS for SOIL CWM
                self.litter_l[step] = daily_output['litter_l'] + \
                    daily_output['cp'][3]
                self.cwd[step] = daily_output['cwd']
                self.litter_fr[step] = daily_output['litter_fr']
                self.lnc[:, step] = daily_output['lnc']
                wtot = self.wp_water_upper_mm + self.wp_water_lower_mm
                s_out = soil_dec.carbon3(self.soil_temp, wtot / self.wmax_mm, self.litter_l[step],
                                         self.cwd[step], self.litter_fr[step], self.lnc[:, step],
                                         self.sp_csoil, self.sp_snc)

                soil_out = catch_out_carbon3(s_out)

                # Organic C N & P
                self.sp_csoil = soil_out['cs']
                self.sp_snc = soil_out['snc']
                idx = np.where(self.sp_snc < 0.0)[0]
                if len(idx) > 0:
                    for i in idx:
                        self.sp_snc[i] = 0.0

                # IF NUTRICYCLE:
                if nutri_cycle:
                    # UPDATE ORGANIC POOLS
                    self.sp_organic_n = self.sp_snc[:2].sum()
                    self.sp_sorganic_n = self.sp_snc[2:4].sum()
                    self.sp_organic_p = self.sp_snc[4:6].sum()
                    self.sp_sorganic_p = self.sp_snc[6:].sum()
                    self.sp_available_p += soil_out['pmin']
                    self.sp_available_n += soil_out['nmin']
                    # NUTRIENT DINAMICS
                    # Inorganic N
                    self.sp_in_n += self.sp_available_n + self.sp_so_n
                    self.sp_so_n = soil_dec.sorbed_n_equil(self.sp_in_n)
                    self.sp_available_n = soil_dec.solution_n_equil(
                        self.sp_in_n)
                    self.sp_in_n -= self.sp_so_n + self.sp_available_n

                    # Inorganic P
                    self.sp_in_p += self.sp_available_p + self.sp_so_p
                    self.sp_so_p = soil_dec.sorbed_p_equil(self.sp_in_p)
                    self.sp_available_p = soil_dec.solution_p_equil(
                        self.sp_in_p)
                    self.sp_in_p -= self.sp_so_p + self.sp_available_p

                    # Sorbed P
                    if self.pupt[1, step] > 0.75:
                        rwarn(
                            f"Puptk_SO > soP_max - 987 | in spin{s}, step{step} - {self.pupt[1, step]}")
                        self.pupt[1, step] = 0.0

                    if self.pupt[1, step] > self.sp_so_p:
                        rwarn(
                            f"Puptk_SO > soP_pool - 992 | in spin{s}, step{step} - {self.pupt[1, step]}")

                    self.sp_so_p -= self.pupt[1, step]

                    try:
                        t1 = np.all(self.sp_snc > 0.0)
                    except:
                        if self.sp_snc is None:
                            self.sp_snc = np.zeros(shape=8,)
                            t1 = True
                        elif self.sp_snc is not None:
                            t1 = True
                        rwarn(f"Exception while handling sp_snc pool")
                    if not t1:
                        self.sp_snc[np.where(self.sp_snc < 0)[0]] = 0.0
                    # ORGANIC nutrients uptake
                    # N
                    if self.nupt[1, step] < 0.0:
                        rwarn(
                            f"NuptkO < 0 - 1003 | in spin{s}, step{step} - {self.nupt[1, step]}")
                        self.nupt[1, step] = 0.0
                    if self.nupt[1, step] > 2.5:
                        rwarn(
                            f"NuptkO  > max - 1007 | in spin{s}, step{step} - {self.nupt[1, step]}")
                        self.nupt[1, step] = 0.0

                    total_on = self.sp_snc[:4].sum()

                    if total_on > 0.0:
                        frsn = [i / total_on for i in self.sp_snc[:4]]
                    else:
                        frsn = [0.0, 0.0, 0.0, 0.0]

                    for i, fr in enumerate(frsn):
                        self.sp_snc[i] -= self.nupt[1, step] * fr

                    idx = np.where(self.sp_snc < 0.0)[0]
                    if len(idx) > 0:
                        for i in idx:
                            self.sp_snc[i] = 0.0

                    self.sp_organic_n = self.sp_snc[:2].sum()
                    self.sp_sorganic_n = self.sp_snc[2:4].sum()

                    # P
                    if self.pupt[2, step] < 0.0:
                        rwarn(
                            f"PuptkO < 0 - 1020 | in spin{s}, step{step} - {self.pupt[2, step]}")
                        self.pupt[2, step] = 0.0
                    if self.pupt[2, step] > 1.0:
                        rwarn(
                            f"PuptkO  > max - 1024 | in spin{s}, step{step} - {self.pupt[2, step]}")
                        self.pupt[2, step] = 0.0
                    total_op = self.sp_snc[4:].sum()
                    if total_op > 0.0:
                        frsp = [i / total_op for i in self.sp_snc[4:]]
                    else:
                        frsp = [0.0, 0.0, 0.0, 0.0]
                    for i, fr in enumerate(frsp):
                        self.sp_snc[i + 4] -= self.pupt[2, step] * fr

                    idx = np.where(self.sp_snc < 0.0)[0]
                    if len(idx) > 0:
                        for i in idx:
                            self.sp_snc[i] = 0.0

                    self.sp_organic_p = self.sp_snc[4:6].sum()
                    self.sp_sorganic_p = self.sp_snc[6:].sum()

                    # Raise some warnings
                    if self.sp_organic_n < 0.0:
                        self.sp_organic_n = 0.0
                        rwarn(f"ON negative in spin{s}, step{step}")
                    if self.sp_sorganic_n < 0.0:
                        self.sp_sorganic_n = 0.0
                        rwarn(f"SON negative in spin{s}, step{step}")
                    if self.sp_organic_p < 0.0:
                        self.sp_organic_p = 0.0
                        rwarn(f"OP negative in spin{s}, step{step}")
                    if self.sp_sorganic_p < 0.0:
                        self.sp_sorganic_p = 0.0
                        rwarn(f"SOP negative in spin{s}, step{step}")

                    # CALCULATE THE EQUILIBTIUM IN SOIL POOLS
                    # Soluble and inorganic pools
                    if self.pupt[0, step] > 1e2:
                        rwarn(
                            f"Puptk > max - 786 | in spin{s}, step{step} - {self.pupt[0, step]}")
                        self.pupt[0, step] = 0.0
                    self.sp_available_p -= self.pupt[0, step]

                    if self.nupt[0, step] > 1e3:
                        rwarn(
                            f"Nuptk > max - 792 | in spin{s}, step{step} - {self.nupt[0, step]}")
                        self.nupt[0, step] = 0.0
                    self.sp_available_n -= self.nupt[0, step]

                # END SOIL NUTRIENT DYNAMICS

                # # #  store (np.array) outputs
                if save:
                    assert self.save == True
                    self.carbon_costs[step] = daily_output['c_cost_cwm']
                    self.emaxm.append(daily_output['epavg'])
                    self.tsoil.append(self.soil_temp)
                    self.photo[step] = daily_output['phavg']
                    self.aresp[step] = daily_output['aravg']
                    self.npp[step] = daily_output['nppavg']
                    self.lai[step] = daily_output['laiavg']
                    self.rcm[step] = daily_output['rcavg']
                    self.f5[step] = daily_output['f5avg']
                    self.evapm[step] = daily_output['evavg']
                    self.wsoil[step] = self.wp_water_upper_mm
                    self.swsoil[step] = self.wp_water_lower_mm
                    self.rm[step] = daily_output['rmavg']
                    self.rg[step] = daily_output['rgavg']
                    self.wue[step] = daily_output['wueavg']
                    self.cue[step] = daily_output['cueavg']
                    self.cdef[step] = daily_output['c_defavg']
                    self.vcmax[step] = daily_output['vcmax']
                    self.specific_la[step] = daily_output['specific_la']
                    self.cleaf[step] = daily_output['cp'][0]
                    self.cawood[step] = daily_output['cp'][1]
                    self.cfroot[step] = daily_output['cp'][2]
                    self.hresp[step] = soil_out['hr']
                    self.csoil[:, step] = soil_out['cs']
                    self.inorg_n[step] = self.sp_in_n
                    self.inorg_p[step] = self.sp_in_p
                    self.sorbed_n[step] = self.sp_so_n
                    self.sorbed_p[step] = self.sp_so_p
                    self.snc[:, step] = soil_out['snc']
                    self.nmin[step] = self.sp_available_n
                    self.pmin[step] = self.sp_available_p
                    self.area[self.vp_lsid, step] = self.vp_ocp
                    self.lim_status[:, self.vp_lsid,
                                    step] = daily_output['limitation_status'][:, self.vp_lsid]
                    self.uptake_strategy[:, self.vp_lsid,
                                         step] = daily_output['uptk_strat'][:, self.vp_lsid]

                if ABORT:
                    rwarn("NO LIVING PLS - ABORT")
            gc.collect()
            if save:
                if s > 0:
                    while True:
                        if sv.is_alive():
                            sleep(0.5)
                        else:
                            break

                self.flush_data = self._flush_output(
                    'spin', (start_index, end_index))
                sv = Thread(target=self._save_output, args=(self.flush_data,))
                sv.start()
        if save:
            while True:
                if sv.is_alive():
                    sleep(0.5)
                else:
                    break
        gc.collect()
        return None

    def run_caete_allom(self,
                        start_date,
                        end_date,
                        spinup = 0,
                        fix_co2 = None,
                        save = True,
                        nutri_cycle = False,
                        recruitment = False, #Novo argumento para o RECRUTAMENTO: False por padrão, True quando houver o evento
                        light_competition=True):
            
        """ start_date [str]   "yyyymmdd" Start model execution

            end_date   [str]   "yyyymmdd" End model execution

            spinup     [int]   Number of repetitions in spinup. 0 for no spinup

            fix_co2    [Float] Fixed value for ATM [CO2]
                       [int]   Fixed value for ATM [CO2]
                       [str]   "yyyy" Corresponding year of an ATM [CO2]

            This function run the fortran subroutines and manage data flux. It
            is the proper CAETÊ-DVM execution in the start_date - end_date period

            This function is analogous to run_caete but this one considers allocation
            constrained by allometry relationships.

            nutri_cycle [bool] False: carbon only. N and P are passed to the fortran
                               code as non-limiting pools, plant N/P reserves are not
                               tracked and the soil pools are left untouched.
                               True: growth is limited by the soil N and P pools;
                               plant uptake and litter (C, N, P) are exchanged with
                               the soil pools (soil_dec) every day.
        """
        #verify if the gridcell has input data
        assert self.filled, "The gridcell has no input data"

        #verify fix_co2 (see docstring)
        assert not fix_co2 or type(
           fix_co2) == str or fix_co2 > 0, "A fixed value for ATM[CO2] must be a positive number greater than zero or a proper string "

        ABORT = 0

        if self.plot is True:
            splitter = ","
        else:
            splitter = "\t"

        def find_co2(year):
            for i in self.co2_data:
                if int(i.split(splitter)[0]) == year:
                    return float(i.split(splitter)[1].strip())

        def find_index(start, end):
            result = []
            num = np.arange(self.ssize)
            ind = np.arange(self.sind, self.eind + 1)
            for r, i in zip(num, ind):
                if i == start:
                    result.append(r)
            for r, i in zip(num, ind):
                if i == end:
                    result.append(r)
            return result
        
        # Define start and end dates (read actual arguments)
        start = cftime.real_datetime(int(start_date[:4]), int(
            start_date[4:6]), int(start_date[6:]))
        end = cftime.real_datetime(int(end_date[:4]), int(
            end_date[4:6]), int(end_date[6:]))

        # Check dates sanity
        assert start < end, "start > end"
        assert start >= self.start_date
        assert end <= self.end_date

        # Define time index
        start_index = int(cftime.date2num(
            start, self.time_unit, self.calendar))
        end_index = int(cftime.date2num(end, self.time_unit, self.calendar))

        lb, hb = find_index(start_index, end_index)
        steps = np.arange(lb, hb + 1)
        day_indexes = np.arange(start_index, end_index + 1)
        spin = 1 if spinup == 0 else spinup

        
        # Catch climatic input and make conversions
        temp = self.tas[lb: hb + 1] - 273.15    # ! K to °C
        prec = self.pr[lb: hb + 1] * 86400 # kg m-2 s-1 to  mm/day
        # transforamando de Pascal pra mbar (hPa)
        p_atm = self.ps[lb: hb + 1] * 0.01
        # W m-2 to mol m-2 s-1 ! 0.5 converts RSDS to PAR
        ipar = self.rsds[lb: hb + 1] * 0.5 / 2.18e5
        ru = self.rhs[lb: hb + 1] / 100.0
        # net radiation (W m-2): available energy for the Penman equations
        # (FAO-56, Allen et al. 1998; see note [N3] in hydro_caete.py)
        doy = np.array([d.dayofyr for d in cftime.num2date(day_indexes, self.time_unit, self.calendar)])
        rnet = net_radiation(self.rsds[lb: hb + 1], temp, ru, 89.75 - 0.5 * self.y, doy)

        year0 = start.year
        co2 = find_co2(year0)
        count_days = start.dayofyr - 2
        loop = 0
        next_year = 0.0

        fix_co2_p = False
        if fix_co2 is None:
            fix_co2_p = False
        elif type(fix_co2) == int or type(fix_co2) == float:
            co2 = fix_co2
            fix_co2_p = True
        elif type(fix_co2) == str:
            assert type(int(
                fix_co2)) == int, "The string(\"yyyy\") for the fix_co2 argument must be an year between 1901-2016"
            co2 = find_co2(int(fix_co2))
            fix_co2_p = True

        # Set light competition flag in Fortran module (for any fix_co2 option)
        gp.light_comp = 1 if light_competition else 0

        # Carbon only: no N fixation (trait pdia = 0), so that the plants do
        # not pay the N fixers when N is not limiting
        pls_table_run = self.pls_table
        if not nutri_cycle:
            pls_table_run = np.asfortranarray(self.pls_table.copy())
            pls_table_run[16, :] = 0.0

        #criação do banco de plantulas antes do primeiro dia da simulacao (antes do loop for steps)
        if recruitment:
            self.seedlings_bank = self.vp_lsid.copy() #verificar se precisa colocar o .copy() ou pode ser direto

        for s in range(spin):
            
            if ABORT:
                pID = os.getpid()
                print(f'Closed process PID = {pID}\nGRD = {self.plot_name}\nCOORD = {self.pos}')
                break

            if save:
                self._allocate_output_allom(steps.size)
                self.save = True
            else:
                self._allocate_output_nosave(steps.size)
                self.save = False

            for step in range(steps.size): #make the loop for the size of array (number of days to be simulated)
              
                if fix_co2_p:
                    pass
                else:
                    loop += 1
                    count_days += 1

                    # CAST CO2 ATM CONCENTRATION
                    days = 366 if m.leap(year0) == 1 else 365
                    if count_days == days:
                        count_days = 0
                        year0 = cftime.num2date(day_indexes[step],
                                                self.time_unit, self.calendar).year
                        co2 = find_co2(year0)
                        next_year = (find_co2(year0 + 1) - co2) / days

                    elif loop == 1 and count_days < days:
                        year0 = start.year
                        next_year = (find_co2(year0 + 1) - co2) / \
                            (days - count_days)

                    co2 += next_year

                #chamada das funcoes de recrutamento
            #   if recruitment and dia == 1: #corrigir isso
                    #adicionar as chamadas das funções de recrutamento criadas em class grd:
                    #por estar nessa parte do código, as funções de recrutamento usam os objetos .self do passo de tempo anterior

                # Update soil temperature (used in maintenance respiration)
                self.soil_temp = st.soil_temp(self.soil_temp, temp[step])

                #Inflate Vars
                #Initialize with zero to be fullfilled with data when the running occurs

                cleaf_allom  = np.zeros(npls, order='F')
                croot_allom  = np.zeros(npls, order='F')
                cwood_allom  = np.zeros(npls, order='F')
                cheart_allom = np.zeros(npls, order='F')
                csap_allom   = np.zeros(npls, order='F')
                csto_allom   = np.zeros(npls, order='F')
                dcl_allom    = np.zeros(npls, order='F')
                dcw_allom    = np.zeros(npls, order='F')
                dcr_allom    = np.zeros(npls, order='F')
                dcs_allom    = np.zeros(npls, order='F')
                dch_allom    = np.zeros(npls, order='F')
                dcst_allom   = np.zeros(npls, order='F')
                nsto_allom   = np.zeros(npls, order='F')
                psto_allom   = np.zeros(npls, order='F')
                uptk_costs_allom = np.zeros(npls, order='F')

                # Check the integrity of the data
                assert self.vp_lsid.size == self.vp_cleaf_allom.size, 'different array sizes'

                c = 0 #In each iteration of the loop, the value of c is incremented
                        #allowing access to the elements of the other lists or arrays in the next iteration.

                #Only for alive PLSs:
                    #in the following loop cleaf will retain the values of vp_cleaf in each
                    #indicated index
                for n in self.vp_lsid:
                    cleaf_allom[n]  = self.vp_cleaf_allom[c]
                    cwood_allom[n]  = self.vp_cwood_allom[c]
                    croot_allom[n]  = self.vp_croot_allom[c]
                    cheart_allom[n] = self.vp_cheart_allom[c]
                    csap_allom[n]   = self.vp_csap_allom[c]
                    csto_allom[n]   = self.vp_csto_allom[c]
                    dcl_allom[n]  = self.vp_dcl_allom[c]
                    dcw_allom[n]  = self.vp_dcw_allom[c]
                    dcr_allom[n]  = self.vp_dcr_allom[c]
                    dcs_allom[n]  = self.vp_dcs_allom[c]
                    dch_allom[n]   = self.vp_dch_allom[c]
                    dcst_allom[n]  = self.vp_dcst_allom[c]

                    c += 1

                # Nutrient pools (g m-2) seen by the plants
                if nutri_cycle:
                    assert self.vp_lsid.size == self.vp_nsto_allom.size, 'different array sizes'
                    nsto_allom[self.vp_lsid] = self.vp_nsto_allom
                    psto_allom[self.vp_lsid] = self.vp_psto_allom
                    uptk_costs_allom[self.vp_lsid] = self.sp_uptk_costs_allom
                    mineral_n = self.sp_available_n
                    labile_p  = self.sp_available_p
                    org_n     = self.sp_snc[:4].sum()
                    sorbed_p  = self.sp_so_p
                    org_p     = self.sp_snc[4:].sum()
                else:
                    # Carbon only: non-limiting N and P
                    mineral_n = NO_NUTRIENT_LIMITATION
                    labile_p  = NO_NUTRIENT_LIMITATION
                    org_n     = 0.0
                    sorbed_p  = 0.0
                    org_p     = 0.0

                #call budget
                out_allom = model_allom.daily_budget_allom(
                    step, 
                    pls_table_run,
                    self.wp_water_upper_mm,
                    self.wp_water_lower_mm,
                    self.wmax_mm,
                    self.soil_temp,
                    temp[step],
                    p_atm[step],
                    ipar[step],
                    ru[step],
                    rnet[step],
                    mineral_n,
                    labile_p,
                    org_n,
                    sorbed_p,
                    org_p,
                    nsto_allom,
                    psto_allom,
                    uptk_costs_allom,
                    co2,
                    cleaf_allom,
                    cwood_allom,
                    croot_allom,
                    csap_allom,
                    cheart_allom,
                    csto_allom,
                    dcl_allom,
                    dcw_allom,
                    dcr_allom,
                    dcs_allom,
                    dch_allom,
                    dcst_allom)
                
                # Create a dict with the function output
                daily_output_allom = catch_out_budget_allom(out_allom)

                self.vp_lsid = np.where(daily_output_allom['ocpavg'] > 0.0)[0]
                self.vp_ocp_allom = daily_output_allom['ocpavg'][self.vp_lsid]
                self.ls[step] = self.vp_lsid.size
                
                #no living PLS

                #when there is no need to save (spinup)
                if self.vp_lsid.size < 1 and not save:
                    self.vp_lsid = np.sort(
                        np.array(
                            rd.sample(list(np.arange(gp.npls)), int(gp.npls - 5))))
                    rwarn(
                        f"Gridcell {self.xyname} has no living Plant Life Strategies - Re-populating")
                    print('no living PLS and not save')

                    # REPOPULATE
                    # UPDATE vegetation pools
                    # Seedling-scale re-seed pools (kgC/m2) - see the matching
                    # comment on the initial-condition block above for why
                    # heart=80/sap=20/sto=15 caused an immediate NPP collapse.
                    self.vp_cleaf_allom = np.zeros(shape=(npls,), order='F') + 1.0
                    self.vp_croot_allom = np.zeros(shape=(npls,), order='F') + 0.8
                    self.vp_csto_allom = np.zeros(shape=(npls,), order='F') + 0.1

                    #wood tissues = 0 when grass
                    self.vp_cheart_allom = np.zeros(shape=(npls,), order='F')
                    self.vp_csap_allom = np.zeros(shape=(npls,), order='F')
                    self.vp_cwood_allom = np.zeros(shape=(npls,), order='F')

                    #identify if no grass
                    awood = self.pls_table[6, :]
                    for i0, i in enumerate(self.vp_lsid):
                        if awood[i] > 0.0:
                            self.vp_cheart_allom = np.zeros(shape=(npls,), order='F') + 0.0
                            self.vp_csap_allom = np.zeros(shape=(npls,), order='F') + 0.1
                            self.vp_cwood_allom = np.zeros(shape=(npls,), order='F') + self.vp_csap_allom + self.vp_cheart_allom
                    
                    self.vp_dcl_allom = np.zeros(shape=(self.vp_lsid.size,))
                    self.vp_dcw_allom = np.zeros(shape=(self.vp_lsid.size,))
                    self.vp_dcr_allom = np.zeros(shape=(self.vp_lsid.size,))
                    self.vp_dcs_allom = np.zeros(shape=(self.vp_lsid.size,))
                    self.vp_dch_allom = np.zeros(shape=(self.vp_lsid.size,))
                    self.vp_dcst_allom = np.zeros(shape=(self.vp_lsid.size,))

                    self.vp_nsto_allom = np.zeros(shape=(self.vp_lsid.size,))
                    self.vp_psto_allom = np.zeros(shape=(self.vp_lsid.size,))
                    self.sp_uptk_costs_allom = np.zeros(shape=(self.vp_lsid.size,))

                    self.vp_ocp_allom = np.zeros(shape=(self.vp_lsid.size,))
                    del awood
                    self.ls[step] = self.vp_lsid.size

                #when save is true
                else:
                    #when there is no living PLSs ABORT
                    if self.vp_lsid.size < 1:
                        ABORT = 1
                        rwarn(f"Gridcell {self.xyname} has"  + \
                               " no living Plant Life Strategies")

                    #when there is living PLS
                    #Update vegetation pools
                    self.vp_cleaf_allom  = daily_output_allom['dly_cleaf'][self.vp_lsid]
                    self.vp_cwood_allom  = daily_output_allom['dly_cwood'][self.vp_lsid]
                    self.vp_croot_allom  = daily_output_allom['dly_croot'][self.vp_lsid]
                    self.vp_csap_allom   = daily_output_allom['dly_csap'][self.vp_lsid]
                    self.vp_cheart_allom = daily_output_allom['dly_cheart'][self.vp_lsid]
                    self.vp_csto_allom   = daily_output_allom['dly_csto'][self.vp_lsid]

                    self.vp_dcl_allom    = daily_output_allom['dly_dleaf'][self.vp_lsid]
                    self.vp_dcw_allom    = daily_output_allom['dly_dwood'][self.vp_lsid]
                    self.vp_dcr_allom    = daily_output_allom['dly_droot'][self.vp_lsid]
                    self.vp_dcs_allom    = daily_output_allom['dly_dsap'][self.vp_lsid]
                    self.vp_dch_allom    = daily_output_allom['dly_dheart'][self.vp_lsid]
                    self.vp_dcst_allom   = daily_output_allom['dly_dsto'][self.vp_lsid]

                    if nutri_cycle:
                        self.vp_nsto_allom = daily_output_allom['dly_nsto'][self.vp_lsid]
                        self.vp_psto_allom = daily_output_allom['dly_psto'][self.vp_lsid]
                        self.sp_uptk_costs_allom = daily_output_allom['npp2pay'][self.vp_lsid]
                    else:
                        # reserves are not tracked - keep the arrays aligned with vp_lsid
                        self.vp_nsto_allom = np.zeros(shape=(self.vp_lsid.size,))
                        self.vp_psto_allom = np.zeros(shape=(self.vp_lsid.size,))
                        self.sp_uptk_costs_allom = np.zeros(shape=(self.vp_lsid.size,))

                # UPDATE STATE VARIABLES
                # WATER CWM
                # evapotranspiration limited by the soil water above the wilting point
                # (note [N2] in hydro_caete.py); et_real is the water actually removed from the soil
                self.runom[step], et_real = self.swp._update_pool_allom(prec[step], daily_output_allom['evavg'])
                # _update_pool_allom conserves mass and never leaves a layer negative:
                # round-off (< 1e-6 mm) is set to zero; larger deficits are errors
                for layer in ('w1', 'w2'):
                    w_layer = getattr(self.swp, layer)
                    if w_layer < -1.0e-6:
                        raise ValueError(f"negative soil water in {layer} ({w_layer} mm) "
                                         f"at step {step}, {self.plot_name}")
                    if w_layer < 0.0:
                        setattr(self.swp, layer, np.float64(0.0))
                self.wp_water_upper_mm = self.swp.w1
                self.wp_water_lower_mm = self.swp.w2

                # SOIL: litter (C, N, P) inputs, decomposition and plant uptake.
                # Same sequence used in run_caete
                if nutri_cycle:
                    # Plant uptake and Carbon costs of nutrient uptake
                    self.nupt[:, step] = daily_output_allom['nupt']
                    self.pupt[:, step] = daily_output_allom['pupt']

                    # OUTPUTS for SOIL CWM
                    # carbon sent to the N fixers joins the leaf litter (as in run_caete)
                    self.litter_l[step] = daily_output_allom['litter_l'] + \
                        daily_output_allom['ctonfix']
                    self.cwd[step] = daily_output_allom['cwd']
                    self.litter_fr[step] = daily_output_allom['litter_fr']
                    self.lnc[:, step] = daily_output_allom['lnc']
                    wtot = self.wp_water_upper_mm + self.wp_water_lower_mm
                    s_out = soil_dec.carbon3(self.soil_temp, wtot / self.wmax_mm, self.litter_l[step],
                                             self.cwd[step], self.litter_fr[step], self.lnc[:, step],
                                             self.sp_csoil, self.sp_snc)

                    soil_out = catch_out_carbon3(s_out)

                    # Organic C N & P
                    self.sp_csoil = soil_out['cs']
                    self.sp_snc = soil_out['snc']
                    self.sp_snc[self.sp_snc < 0.0] = 0.0

                    # UPDATE ORGANIC POOLS
                    self.sp_organic_n = self.sp_snc[:2].sum()
                    self.sp_sorganic_n = self.sp_snc[2:4].sum()
                    self.sp_organic_p = self.sp_snc[4:6].sum()
                    self.sp_sorganic_p = self.sp_snc[6:].sum()
                    self.sp_available_p += soil_out['pmin']
                    self.sp_available_n += soil_out['nmin']

                    # NUTRIENT DINAMICS
                    # Inorganic N
                    self.sp_in_n += self.sp_available_n + self.sp_so_n
                    self.sp_so_n = soil_dec.sorbed_n_equil(self.sp_in_n)
                    self.sp_available_n = soil_dec.solution_n_equil(
                        self.sp_in_n)
                    self.sp_in_n -= self.sp_so_n + self.sp_available_n

                    # Inorganic P
                    self.sp_in_p += self.sp_available_p + self.sp_so_p
                    self.sp_so_p = soil_dec.sorbed_p_equil(self.sp_in_p)
                    self.sp_available_p = soil_dec.solution_p_equil(
                        self.sp_in_p)
                    self.sp_in_p -= self.sp_so_p + self.sp_available_p

                    # Sorbed P uptake
                    self.sp_so_p = max(0.0, self.sp_so_p - self.pupt[1, step])

                    # ORGANIC nutrients uptake
                    total_on = self.sp_snc[:4].sum()
                    if total_on > 0.0:
                        self.sp_snc[:4] -= self.nupt[1, step] * (self.sp_snc[:4] / total_on)
                    total_op = self.sp_snc[4:].sum()
                    if total_op > 0.0:
                        self.sp_snc[4:] -= self.pupt[2, step] * (self.sp_snc[4:] / total_op)
                    self.sp_snc[self.sp_snc < 0.0] = 0.0

                    self.sp_organic_n = self.sp_snc[:2].sum()
                    self.sp_sorganic_n = self.sp_snc[2:4].sum()
                    self.sp_organic_p = self.sp_snc[4:6].sum()
                    self.sp_sorganic_p = self.sp_snc[6:].sum()

                    # Soluble inorganic pools
                    self.sp_available_p = max(0.0, self.sp_available_p - self.pupt[0, step])
                    self.sp_available_n = max(0.0, self.sp_available_n - self.nupt[0, step])
                # END SOIL NUTRIENT DYNAMICS

                if save and nutri_cycle:
                    self.nsto_allom[step] = np.sum(self.vp_ocp_allom * self.vp_nsto_allom)
                    self.psto_allom[step] = np.sum(self.vp_ocp_allom * self.vp_psto_allom)
                    self.carbon_costs[step] = daily_output_allom['c_cost_cwm']
                    self.hresp[step] = soil_out['hr']
                    self.csoil[:, step] = soil_out['cs']
                    self.snc[:, step] = soil_out['snc']
                    self.inorg_n[step] = self.sp_in_n
                    self.inorg_p[step] = self.sp_in_p
                    self.sorbed_n[step] = self.sp_so_n
                    self.sorbed_p[step] = self.sp_so_p
                    self.nmin[step] = self.sp_available_n
                    self.pmin[step] = self.sp_available_p
                    self.lim_status_allom[:, self.vp_lsid,
                                          step] = daily_output_allom['limitation_status'][:, self.vp_lsid]
                    self.uptake_strategy[:, self.vp_lsid,
                                         step] = daily_output_allom['uptk_strat'][:, self.vp_lsid]

                if save:
                    assert self.save == True

                    self.emaxm.append(daily_output_allom['epavg'])
                    self.tsoil.append(self.soil_temp)
                    self.ph_allom[step]      = daily_output_allom['phavg']
                    self.ar_allom[step]      = daily_output_allom['aravg']
                    self.npp_allom[step]     = daily_output_allom['nppavg']
                    self.lai_allom[step]     = daily_output_allom['laiavg']
                    self.rcm[step]           = daily_output_allom['rcavg']
                    self.f5[step]            = daily_output_allom['f5avg']
                    self.evapm[step]         = et_real
                    self.wsoil[step]         = self.wp_water_upper_mm
                    self.swsoil[step]        = self.wp_water_lower_mm
                    self.rm_allom[step]      = daily_output_allom['rmavg']
                    self.rg_allom[step]      = daily_output_allom['rgavg']
                    self.wue[step]           = daily_output_allom['wueavg']
                    self.vcmax[step]         = daily_output_allom['vcmax']
                    self.specific_la[step]   = daily_output_allom['specific_la']

                    self.cleaf_allom[step]   = daily_output_allom['cleaf_grd']
                    self.cwood_allom[step]   = daily_output_allom['cwood_grd']
                    self.croot_allom[step]   = daily_output_allom['croot_grd']
                    self.csap_allom[step]    = daily_output_allom['csap_grd']
                    self.cheart_allom[step]  = daily_output_allom['cheart_grd']
                    self.csto_allom[step]    = daily_output_allom['csto_grd']
                    
                    self.area_allom[self.vp_lsid, step] = self.vp_ocp_allom


                
                if ABORT:
                    rwarn("No living PLS - ABORT")
            gc.collect()
            if save:
                if s > 0:
                    while True:
                        if sv.is_alive():
                            sleep(0.5)
                        else:
                            break
                self.flush_data = self._flush_output_allom(
                    'spin', (start_index, end_index))
                sv = Thread(target = self._save_output, args=(self.flush_data,))
                sv.start()
        if save:
            while True:
                if sv.is_alive():
                    sleep(0.5)
                else:
                    break
        gc.collect()
        return None
    

    def bdg_spinup(self, start_date, end_date):
        """SPINUP SOIL POOLS - generate soil OM and Organic nutrients inputs for soil spinup
        - Side effect - Start soil water pools pools """

        assert self.filled, "The gridcell has no input data"
        self.budget_spinup = True

        if self.plot:
            splitter = ","
        else:
            splitter = "\t"

        def find_co2(year):
            for i in self.co2_data:
                if int(i.split(splitter)[0]) == year:
                    return float(i.split(splitter)[1].strip())

        def find_index(start, end):
            result = []
            num = np.arange(self.ssize)
            ind = np.arange(self.sind, self.eind + 1)
            for r, i in zip(num, ind):
                if i == start:
                    result.append(r)
            for r, i in zip(num, ind):
                if i == end:
                    result.append(r)
            return result

        # Define start and end dates
        start = cftime.real_datetime(int(start_date[:4]), int(
            start_date[4:6]), int(start_date[6:]))
        end = cftime.real_datetime(int(end_date[:4]), int(
            end_date[4:6]), int(end_date[6:]))
        # Check dates sanity
        assert start < end, "start > end"
        assert start >= self.start_date
        assert end <= self.end_date

        # Define time index
        start_index = int(cftime.date2num(
            start, self.time_unit, self.calendar))
        end_index = int(cftime.date2num(end, self.time_unit, self.calendar))

        lb, hb = find_index(start_index, end_index)
        steps = np.arange(lb, hb + 1)
        day_indexes = np.arange(start_index, end_index + 1)

        # Catch climatic input and make conversions
        temp = self.tas[lb: hb + 1] - 273.15  # ! K to °C
        prec = self.pr[lb: hb + 1] * 86400  # kg m-2 s-1 to  mm/day
        # transforamando de Pascal pra mbar (hPa)
        p_atm = self.ps[lb: hb + 1] * 0.01
        # W m-2 to mol m-2 s-1 ! 0.5 converts RSDS to PAR
        ipar = self.rsds[lb: hb + 1] * 0.5 / 2.18e5
        ru = self.rhs[lb: hb + 1] / 100.0

        year0 = start.year
        co2 = find_co2(year0)
        count_days = start.dayofyr - 2
        loop = 0
        next_year = 0
        wo = []
        llo = []
        cwdo = []
        rlo = []
        lnco = []

        sto = self.vp_sto
        cleaf = self.vp_cleaf
        cwood = self.vp_cwood
        croot = self.vp_croot
        dcl = self.vp_dcl
        dca = self.vp_dca
        dcf = self.vp_dcf
        uptk_costs = np.zeros(npls, order='F')
        # No light competition during soil spinup
        gp.light_comp = 0

        for step in range(steps.size):
            loop += 1
            count_days += 1
            # CAST CO2 ATM CONCENTRATION
            days = 366 if m.leap(year0) == 1 else 365
            if count_days == days:
                count_days = 0
                year0 = cftime.num2date(day_indexes[step],
                                        self.time_unit, self.calendar).year
                co2 = find_co2(year0)
                next_year = (find_co2(year0 + 1) - co2) / days

            elif loop == 1 and count_days < days:
                year0 = start.year
                next_year = (find_co2(year0 + 1) - co2) / \
                    (days - count_days)

            co2 += next_year
            self.soil_temp = st.soil_temp(self.soil_temp, temp[step])

            out = model.daily_budget(self.pls_table, self.wp_water_upper_mm, self.wp_water_lower_mm,
                                 self.soil_temp, temp[step], p_atm[step],
                                 ipar[step], ru[step], self.sp_available_n, self.sp_available_p,
                                 self.sp_snc[:4].sum(
                                 ), self.sp_so_p, self.sp_snc[4:].sum(),
                                 co2, sto, cleaf, cwood, croot,
                                 dcl, dca, dcf, uptk_costs, self.wmax_mm)
            
            # Create a dict with the function output
            daily_output = catch_out_budget(out)
            runoff = self.swp._update_pool(prec[step], daily_output['evavg'])

            self.wp_water_upper_mm = self.swp.w1
            self.wp_water_lower_mm = self.swp.w2
            # UPDATE vegetation pools

            wo.append(np.float64(self.wp_water_upper_mm + self.wp_water_lower_mm))
            llo.append(daily_output['litter_l'])
            cwdo.append(daily_output['cwd'])
            rlo.append(daily_output['litter_fr'])
            lnco.append(daily_output['lnc'])

        f = np.array
        def x(a): return a * 1.25
        return x(f(wo).mean()), x(f(llo).mean()), x(f(cwdo).mean()), x(f(rlo).mean()), x(f(lnco).mean(axis=0,))

    def sdc_spinup(self, water, ll, cwd, rl, lnc):
        """SOIL POOLS SPINUP"""

        for x in range(3000):

            s_out = soil_dec.carbon3(self.soil_temp, water / self.wmax_mm, ll, cwd, rl, lnc,
                                     self.sp_csoil, self.sp_snc)

            soil_out = catch_out_carbon3(s_out)
            self.sp_csoil = soil_out['cs']
            self.sp_snc = soil_out['snc']


class plot(grd):
    """i and j are the latitude and longitude (in that order) of plot location in decimal degrees"""

    def __init__(self, i, j, dump_folder):
        y, x = find_coord(i, j)
        super().__init__(x, y, dump_folder)

        self.plot = True

    def init_plot(self, sdata, stime_i, co2, pls_table, tsoil, ssoil, hsoil):
        """ PREPARE A GRIDCELL TO RUN With PLOT OBSERVED DATA
            sdata : python dict with the proper structure - see the input files e.g. CAETE-DVM/input/central/input_data_175-235.pbz2
            stime_i:  python dict with the proper structure - see the input files e.g. CAETE-DVM/input/central/ISIMIP_HISTORICAL_METADATA.pbz2
            These dicts are build upon .csv climatic data in the file CAETE-DVM/src/k34_experiment.py where you can find an application of the plot class 
            co2: (list) a alist (association list) with yearly cCO2 ATM data(yyyy\t[CO2]\n)
            pls_table: np.ndarray with functional traits of a set of PLant life strategies
            tsoil, ssoil, hsoil: numpy arrays with soil parameters see the file CAETE-DVM/src/k34_experiment.py
        """

        assert self.filled == False, "already done"

        self.data = sdata

        os.makedirs(self.out_dir, exist_ok=True)
        self.flush_data = 0

        self.pr = self.data['pr']
        self.pr = self.pr.astype(np.float64)
        self.ps = self.data['ps']
        self.rsds = self.data['rsds']
        self.tas = self.data['tas']
        self.rhs = self.data['hurs']

        # SOIL AND NUTRIENTS
        self.input_nut = []
        self.nutlist = ['tn', 'tp', 'ap', 'ip', 'op']
        for nut in self.nutlist:
            self.input_nut.append(self.data[nut])
        self.soil_dict = dict(zip(self.nutlist, self.input_nut))
        self.data = None

        # TIME
        self.stime = copy.deepcopy(stime_i)
        self.calendar = self.stime['calendar']
        self.time_index = self.stime['time_index']
        self.time_unit = self.stime['units']
        self.ssize = self.time_index.size
        self.sind = int(self.time_index[0])
        self.eind = int(self.time_index[-1])
        self.start_date = cftime.num2date(
            self.time_index[0], self.time_unit, calendar=self.calendar)
        self.end_date = cftime.num2date(
            self.time_index[-1], self.time_unit, calendar=self.calendar)

        # OTHER INPUTS
        self.pls_table = pls_table.copy()
        self.neighbours = neighbours_index(self.pos, mask)
        self.soil_temp = st.soil_temp_sub(self.tas[:1095] - 273.15)

        # Prepare co2 inputs (we have annually means)
        self.co2_data = copy.deepcopy(co2)

        self.tsoil = []
        self.emaxm = []

        # STATE
        # Water
        ws1 = tsoil[0][self.y, self.x].copy()
        fc1 = tsoil[1][self.y, self.x].copy()
        wp1 = tsoil[2][self.y, self.x].copy()

        ws2 = ssoil[0][self.y, self.x].copy()
        fc2 = ssoil[1][self.y, self.x].copy()
        wp2 = ssoil[2][self.y, self.x].copy()

        self.swp = soil_water(ws1, ws2, fc1, fc2, wp1, wp2)
        self.wp_water_upper_mm = self.swp.w1
        self.wp_water_lower_mm = self.swp.w2
        self.wmax_mm = np.float64(self.swp.w1_max + self.swp.w2_max)

        self.theta_sat = hsoil[0][self.y, self.x].copy()
        self.psi_sat = hsoil[1][self.y, self.x].copy()
        self.soil_texture = hsoil[2][self.y, self.x].copy()

        # Biomass
        self.vp_cleaf = np.zeros(shape=(npls,), order='F') + 1.0
        self.vp_croot = np.zeros(shape=(npls,), order='F') + 1.0
        self.vp_cwood = np.zeros(shape=(npls,), order='F') + 0.1
        self.vp_cwood[pls_table[6,:] == 0.0] = 0.0

        a, b, c, d = m.pft_area_frac(
            self.vp_cleaf, self.vp_croot, self.vp_cwood, self.pls_table[6, :])
        self.vp_lsid = np.where(a > 0.0)[0]
        self.ls = self.vp_lsid.size
        del a, b, c, d
        self.vp_dcl = np.zeros(shape=(npls,), order='F')
        self.vp_dca = np.zeros(shape=(npls,), order='F')
        self.vp_dcf = np.zeros(shape=(npls,), order='F')
        self.vp_ocp = np.zeros(shape=(npls,), order='F')
        self.vp_sto = np.zeros(shape=(3, npls), order='F')

        # # # SOIL
        self.sp_csoil = np.zeros(shape=(4,), order='F') + 1.0
        self.sp_snc = np.zeros(shape=(8,), order='F') + 0.1
        self.sp_available_p = self.soil_dict['ap']
        self.sp_available_n = 0.2 * self.soil_dict['tn']
        self.sp_in_n = 0.4 * self.soil_dict['tn']
        self.sp_so_n = 0.2 * self.soil_dict['tn']
        self.sp_so_p = self.soil_dict['tp'] - sum(self.input_nut[2:])
        self.sp_in_p = self.soil_dict['ip']
        self.sp_uptk_costs = np.zeros(npls, order='F')
        self.sp_organic_n = 0.1 * self.soil_dict['tn']
        self.sp_sorganic_n = 0.1 * self.soil_dict['tn']
        self.sp_organic_p = 0.5 * self.soil_dict['op']
        self.sp_sorganic_p = self.soil_dict['op'] - self.sp_organic_p

        self.outputs = dict()
        self.filled = True

        return None
