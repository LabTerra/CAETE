! Copyright 2017- LabTerra

!     This program is free software: you can redistribute it and/or modify
!     it under the terms of the GNU General Public License as published by
!     the Free Software Foundation, either version 3 of the License, or
!     (at your option) any later version.

!     This program is distributed in the hope that it will be useful,
!     but WITHOUT ANY WARRANTY; without even the implied warranty of
!     MERCHANTABILITY or FITNESS FOR A PARTICULAR 2PURPOSE.  See the
!     GNU General Public License for more details.

!     You should have received a copy of the GNU General Public License
!     along with this program.  If not, see <http://www.gnu.org/licenses/>.

! AUTHORS: *, JP Darela, Bianca Rius, Helena do Prado, David Lapola
! *This program is based on the work of those that gave us the INPE-CPTEC-PVM2 model

module photo

   ! Module defining functions related with CO2 assimilation and other processes in CAETE
   ! Some of these functions are based in CPTEC-PVM2, others are new features
   use types
   use, intrinsic :: ieee_arithmetic
   implicit none
   private



   ! functions(f) and subroutines(s) defined here
   public ::                    &
        gross_ph               ,& ! (f), gross photosynthesis (kgC m-2 y-1)
        leaf_area_index        ,& ! (f), leaf area index(m2 m-2)
        f_four                 ,& ! (f), auxiliar function (calculates f4sun or f4shade or sunlai)
      !   spec_leaf_area         ,& ! (f), specific leaf area (m2 g-1)
      !   sla_reich              ,& ! (f), specific leaf area (m2 g-1)
        sla_trait              ,& ! (f), specific leaf area (m2 gC-1) from the SLA trait (mm2 mg-1)
        leaf_long              ,& ! (f), leaf longevity from SLA (months) - Sakschewsky et al. 2016
        water_stress_modifier  ,& ! (f), F5 - water stress modifier (dimensionless)
        water_stress_modifier_allom ,& ! (f), F5 with the canopy conductance (allometric version)
        leaf_age_factor        ,& ! (f), effect of leaf age on photosynthetic rate
        photosynthesis_rate    ,& ! (s), leaf level CO2 assimilation rate (molCO2 m-2 s-1)
        photosynthesis_rate_allom ,& ! (s), as photosynthesis_rate, ci from the Medlyn conductance (allometric version)
        leaf_gross_rate        ,& ! (f), gross leaf assimilation for a given leaf irradiance (molCO2 m-2 s-1)
        vcmax_a                ,& ! (f), VCmax from domingues et al. 2010 (eq.1)
        vcmax_a1               ,& ! (f), VCmax from domingues et al. 2010 (eq.2)
        vcmax_b                ,& ! (f), VCmax from domingues et al. 2010 (eq.1 Table SM)
        canopy_resistence      ,& ! (f), Canopy resistence (from Medlyn et al. 2011a) (s/m)
        stomatal_conductance   ,& ! (f), IN DEVELOPMENT - return stomatal conductance
        vapor_p_defcit         ,& ! (f), Vapor pressure defcit  (kPa)
        transpiration          ,&
        tetens                 ,& ! (f), Maximum vapor pressure (hPa)
        nrubisco               ,& ! (f), Fraction of N not in lignin (disponible to rubisco)
        m_resp                 ,& ! (f), maintenance respiration (plants)
        leaf_maint_resp        ,& ! (f), leaf term of m_resp (kgC m-2 yr-1), for the net assimilation (allometric version)
        sto_resp               ,&
        realized_npp           ,&
        spinup2                ,& ! (s), SPINUP function for CVEG pools
        spinup3                ,& ! (s), SPINUP function to check the viability of Allocation/residence time combinations
        g_resp                 ,& ! (f), growth Respiration (kg m-2 yr-1)
        pft_area_frac          ,& ! (s), area fraction by biomass
        water_ue               ,&
        leap                   ,&
        ttype                  ,&
        pls_allometry          ,& ! (s) Plant life strategies allometry (height, diameter, crown area) functions
        se_module                 ! (s) Subroutine to calculate SE (regulation)      

contains

   subroutine ttype()
      use types

      type t1
      integer(i_4) :: att1
      integer(i_4) :: att2
      integer(i_4) :: att3
      end type t1

      type(t1), dimension(2) :: test
      integer(i_4) :: i
      test(1)%att1 = 23234523
      test(1)%att2 = 1223452
      test(1)%att3 = 4421524

      test(2)%att1 = 0
      test(2)%att2 = 0
      test(2)%att3 = 0


      do i = 1, 2
         print *, i, "ELEMENTO"
         print*, test(i)%att1
         print*, test(i)%att2
         print*, test(i)%att3
      enddo

   end subroutine ttype


   function leap(year) result(is_leap)
      use types

      integer(i_4),intent(in) :: year
      logical(l_1) :: is_leap

      logical(l_1) :: by4, by100, by400

      by4 = (mod(year,4) .eq. 0)
      by100 = (mod(year,100) .eq. 0)
      by400 = (mod(year,400) .eq. 0)

      is_leap = by4 .and. (by400 .or. (.not. by100))

   end function leap

   !=================================================================
   !=================================================================

   function gross_ph(f1sun, f1shade, cleaf, sla) result(ph)
      ! Returns gross photosynthesis rate (kgC m-2 y-1) (GPP)
      !
      ! [SUN/SHADE]
      ! The previous version used a single f1 multiplied by (f4sun + f4shade),
      ! implicitly assuming sun and shade leaves fix carbon at the same rate.
      ! That contradicts De Pury & Farquhar (1997), where f4sun and f4shade are
      ! geometry-specific area integrals meaningful only when paired with their
      ! respective irradiance-driven assimilation rates.
      ! The correct canopy GPP is: A_sun*f4sun + A_shade*f4shade
      ! (De Pury & Farquhar 1997, Eq. 24).

      ! [PHENOLOGY]
      ! Leaf C is divided into three cohorts (young, mature, old)
      ! Each cohort has its own sunlit and shaded assimilation rates
      !
      ! [CANOPY ASSUMPTION]
      ! Sunlit and shaded area factors are calculated for the whole canopy
      ! These factors are distributed among cohorts according to their
      ! fraction of total leaf carbon
      ! This assumes the same relative light exposure for all cohorts,
      ! without explicitly representing vertical leaf distribution.
      
      use types, only: r_4, r_8
      !implicit none

      ! f1sun : assimilation rate of sun leaves   (molCO2 m-2 s-1)
      ! f1shade: assimilation rate of shade leaves (molCO2 m-2 s-1)
      real(r_8),dimension(3),intent(in) :: f1sun   ! molCO2 m-2 s-1 — sun leaves
      real(r_8),dimension(3),intent(in) :: f1shade ! molCO2 m-2 s-1 — shade leaves
      real(r_8),dimension(3),intent(in) :: cleaf   ! kgC m-2
      real(r_8),intent(in) :: sla     ! m2 gC-1
      real(r_8) :: ph

      real(r_8) :: f4sun, f4shade, cleaf_total
      real(r_8),dimension(3) :: cohort_frac
      real(r_4),dimension(3) :: ph_aux

      ! Fraction of total leaf carbon in each cohort
      cleaf_total = sum(max(cleaf(:), 0.0D0))
      cohort_frac(:) = 0.0D0 ! initialize cohort fractions to zero

      ! Calculate the relative contribution of each leaf cohort
      if (cleaf_total .gt. 0.0D0) then
      cohort_frac(:) = max(cleaf(:), 0.0D0) / cleaf_total
      endif

      f4sun   = f_four(1, cleaf(:), sla)
      f4shade = f_four(2, cleaf(:), sla)

      ! Canopy GPP = A_sun*f4sun + A_shade*f4shade
      ! Replaces the previous: f1*(f4sun+f4shade)
      ! Weight cohort photosynthesis by its fraction of leaf carbon,
      ! where cohort_fract prevent the use of repeated full canopy area
      ph_aux(:) = real(0.012D0 * 31557600.0D0 * cohort_frac(:) * (f1sun(:)*f4sun + f1shade(:)*f4shade), r_4)
      !ph_aux(:) = real((0.012D0 * 31557600.0D0 * (f1sun(:)*f4sun + f1shade(:)*f4shade)), r_8)
      ph = sum(ph_aux(:))

      if(ph .lt. 0.0) ph = 0.0

      !print *, '===== GPP COHORT CHECK ====='
      !print *, 'Leaf carbon:', cleaf(:)
      !print *, 'Total LAI:', leaf_area_index(cleaf(:), sla)
      !print *, 'Sunlit area factor:', f4sun
      !print *, 'Shaded area factor:', f4shade
      !print *, 'GPP by cohort:', ph_aux(:)
      !print *, 'Total GPP:', ph
      !print *, '============================'

   end function gross_ph

   !=================================================================
   !=================================================================

   function leaf_area_index(cleaf, sla) result(lai)
      ! Returns Leaf Area Index m2 m-2

      use types, only: r_8
      !implicit none

      real(r_8),dimension(3),intent(in) :: cleaf !kgC m-2
      real(r_8),intent(in) :: sla   !m2 gC-1
      real(r_8) :: lai

      real(r_8) :: cl_total
      cl_total = sum(cleaf(:))

      lai  = cl_total * 1.0D3 * sla  ! Converts cleaf from (KgC m-2) to (gCm-2)

      if(lai .lt. 0.0D0) lai = 0.0D0

      ! No upper clamp here on purpose: LAI should stay physically reasonable
      ! because cleaf itself is bounded (initial condition scaled by SLA in
      ! caete.py, and afterward by the pipe-model leaf/sapwood allometry in
      ! alloc3.f90), not because this function caps the arithmetic.

   end function leaf_area_index

   !=================================================================
   !=================================================================

   ! function sla_reich(tau_leaf) result(sla)
   !    ! based on Reich et al. 1997
   !    use types, only : r_8
   !    !implicit none

   !    real(r_8),intent(in) :: tau_leaf  !years
   !    real(r_8):: sla   !cm2 gC-1

   !    real(r_8) :: tl0

   !    tl0 = tau_leaf * 12.0D0

   !    sla = 266.0D0 * (tl0 ** (-0.55D0))

   ! end function sla_reich

   !=================================================================
   !=================================================================

   ! function spec_leaf_area(tau_leaf) result(sla)
   !    ! based on JeDi DGVM
   !    use types, only : r_8
   !    !implicit none

   !    real(r_8),intent(in) :: tau_leaf  !years
   !    real(r_8):: sla   !m2 gC-1

   !    ! real(r_8) :: n_tau_leaf, tl0

   !    ! n_tau_leaf = (tau_leaf - 0.08333333)/(8.33333333 - 0.08333333)

   !    ! ! tl0 = (365.242D0 / 12.0D0) * (10.0D0 ** (2.0D0*n_tau_leaf))
   !    ! ! Tweak the function to 'convert' Leaf Longevity to C residence time (MRT) 
   !    ! tl0 = ((365.242D0 / 12.0D0) - 10.45) * (2.718281828459045D0 ** (2.0D0*n_tau_leaf))

   !    sla = sla_reich(tau_leaf) * 0.0001D0 !(3D-2 * (365.2420D0 / tl0) ** (-0.460D0))

   ! end function spec_leaf_area

   !=================================================================
   !=================================================================

   function sla_trait(sla_dm) result(sla)
      ! SLA of the PLS from its SLA trait (sla_random, plsgen.py).
      ! mm2 mg-1 of dry mass = m2 kg-1 of dry mass; carbon = 47% of dry mass
      use types, only : r_8

      real(r_8),intent(in) :: sla_dm  !mm2 mg-1 (dry mass)
      real(r_8):: sla                 !m2 gC-1

      real(r_8), parameter :: c_frac = 0.47D0 !gC g-1 (dry mass)

      sla = sla_dm * 1.0D-3 / c_frac

   end function sla_trait

   !=================================================================
   !=================================================================
   function leaf_long(sla) result(ll)
      ! Leaf longevity from SLA - Sakschewsky et al. (2016)
      ! LL (months) = 138.35 * SLA (mm2/mg) ^ (-1.128)
      
      use types, only : r_8
      !implicit none

      real(r_8), intent(in) :: sla  !mm2/mg de massa seca
      real(r_8) :: ll               !leaf longevity (months)

      ll = 138.35D0 * (sla ** (-1.128D0))

   end function leaf_long

   !=================================================================
   !=================================================================

   function f_four(fs,cleaf,sla) result(lai_ss)
      ! Function used to scale LAI from leaf to canopy level (2 layers)
      use types, only: i_4, r_8
      use photo_par, only: p26, p27
      !implicit none

      integer(i_4),intent(in) :: fs !function mode:
      ! 1  == f4sun   --->  to gross assimilation
      ! 2  == f4shade --->  too
      ! 90 == sun LAI
      ! 20 == shade LAI
      ! Any other number returns sunlai (not scaled to canopy)

      real(r_8),dimension(3),intent(in) :: cleaf ! carbon in leaf (kg m-2)
      real(r_8),intent(in) :: sla   ! specific leaf area (m2 gC-1)
      real(r_8) :: lai_ss           ! leaf area index (m2 m-2)

      real(r_8) :: lai
      real(r_8) :: sunlai
      real(r_8) :: shadelai

      lai = leaf_area_index(cleaf(:), sla)

      sunlai = (1.0D0-(exp(-p26*lai)))/p26

      ! shadelai saturates with LAI (Beer-Lambert with the diffuse extinction
      ! coefficient p27), so that the GPP of the shaded leaves does not grow
      ! without bound with the leaf carbon.
      shadelai = (1.0D0-(exp(-p27*lai)))/p27

      lai_ss = sunlai

      if (fs .eq. 90) then
         return
      endif
      if (fs .eq. 20) then
         lai_ss = shadelai
         return
      endif

      !Scaling-up to canopy level (dimensionless)
      !------------------------------------------
      !Sun/Shade approach to canopy scaling - De Pury & Farquhar (1997)
      ! f4sun  = Lsl = (1 - exp(-kb*LAI)) / kb = sunlai   (Eq. A1)
      ! f4shade = Lsh = (1 - exp(-kd*LAI)) / kd = shadelai (bounded)
      ! GPP_canopy = A_sun*f4sun + A_shade*f4shade
      !------------------------------------------------------------------------
      if(fs .eq. 1) then
         lai_ss = sunlai
         return
      endif

      if(fs .eq. 2) then
         lai_ss = shadelai
         return
      endif
   end function f_four

   !=================================================================
   !=================================================================

   function water_stress_modifier(w, cfroot, rc, ep, wmax) result(f5)
      use types, only: r_8
      use global_par, only: csru, alfm, gm, rcmin, rcmax
      !implicit none

      real(r_8),intent(in) :: w      !soil water mm
      real(r_8),intent(in) :: cfroot !carbon in fine roots kg m-2
      real(r_8),intent(in) :: rc     !Canopy resistence 1/(micromol(CO2) m-2 s-1)
      real(r_8),intent(in) :: ep
      real(r_8),intent(in) :: wmax     !potential evapotranspiration
      real(r_8) :: f5


      real(r_8) :: pt, rc_aux, rcmin_aux, ep_aux
      real(r_8) :: gc
      real(r_8) :: wa
      real(r_8) :: d
      real(r_8) :: f5_64

      wa = w/wmax
      rc_aux = real(rc, kind=r_8)
      rcmin_aux = real(rcmin, kind=r_8)
      ep_aux = real(ep, kind=r_8)
      if (rc .gt. rcmax) rc_aux = real(rcmax, r_8)

      pt = csru*(cfroot*1000.0D0) * wa  !(based in Pavlick et al. 2013; *1000. converts kgC/m2 to gC/m2)
      if(rc_aux .gt. rcmin) then
         gc = (1.0D0/(rc_aux * 1.15741D-08))  ! s/m
      else
         gc =  1.0D0/(rcmin_aux * 1.15741D-8) ! BIANCA E HELENA - Mudei este esquema..
      endif

      !d =(ep * alfm) / (1. + gm/gc) !(based in Gerten et al. 2004)
      d = (ep_aux * alfm) / (1.0D0 + (gm/gc))
      if(d .gt. 0.0D0) then
         f5_64 = pt/d
         ! print*, f5_64, 'f564'
         f5_64 = exp((f5_64 * (-0.1D0)))
         f5_64 = 1.0D0 - f5_64
      else
         f5_64 = wa
      endif

      f5 = f5_64
      if (f5 .lt. 0.0D0) f5 = 0.0D0
   end function water_stress_modifier

   function water_stress_modifier_allom(w, cfroot, rc, ep, wmax) result(f5)
      ! As water_stress_modifier, used only by the allometric version (prod_allom).
      ! Demand as in Gerten et al. (2004): D = Eeq * alfm / (1 + gm/gc), with
      ! ep = equilibrium evapotranspiration (equilibrium_evap) and gc the potential
      ! CANOPY conductance (rc = canopy resistance, s m-1). The minimum leaf
      ! resistance (rcmin) is not applied, since rc is a canopy value.
      ! See note [N6] in budget_allom.f90.
      use types, only: r_8
      use global_par, only: csru, alfm, gm, rcmax
      real(r_8),intent(in) :: w      !soil water (mm)
      real(r_8),intent(in) :: cfroot !carbon in fine roots (kg m-2)
      real(r_8),intent(in) :: rc     !potential canopy resistance (s m-1)
      real(r_8),intent(in) :: ep     !equilibrium evapotranspiration (mm/day)
      real(r_8),intent(in) :: wmax   !soil water at saturation (mm)
      real(r_8) :: f5
      real(r_8) :: wa, pt, gc, d

      wa = w / wmax
      pt = csru * (cfroot * 1000.0D0) * wa      ! supply, Pavlick et al. (2013), mm/day
      gc = 1.0D0 / (min(rc, rcmax) * 1.15741D-08) ! canopy conductance, mm/day
      d = (ep * alfm) / (1.0D0 + (gm / gc))     ! demand, Gerten et al. (2004), mm/day
      if (d .gt. 0.0D0) then
         f5 = 1.0D0 - exp(-0.1D0 * pt / d)
      else
         f5 = wa
      endif
      if (f5 .lt. 0.0D0) f5 = 0.0D0
   end function water_stress_modifier_allom

   ! =============================================================
   ! =============================================================

   function leaf_age_factor(mu, acrit, a) result(fa)    
      ! based in Caldararu et al. 2014
      use types

      real(r_8), intent(in) :: mu, acrit, a
      real(r_8) :: fa

      fa = amin1(1.0, exp(mu * (acrit-a)))
   end function

   !=================================================================
   !=================================================================

   function canopy_resistence(vpd_in,f1_in,g1,ca,temp) result(rc2_in)
      ! return stomatal resistence based on Medlyn et al. 2011a
      ! Coded by Helena Alves do Prado
      use global_par, only: rcmin, rcmax
      use types, only: r_8


      !implicit none

      real(r_8),dimension(3),intent(in) :: f1_in    !Photosynthesis (molCO2/m2/s)
      real(r_8),intent(in) :: vpd_in   !hPa
      real(r_8),intent(in) :: g1       ! model m (slope) (sqrt(kPa))
      real(r_8),intent(in) :: ca
      real(r_8) :: rc2_in              !Canopy resistence (sm-1)
      ! +++ BC +++
      real(r_8),intent(in) :: temp     !Air temperature (°C) ~ to calculate the conversion factor dinamically
      ! +++ BC +++

      !     Internal
      !     --------
      real(r_8),dimension(3) :: gs_aux
      real(r_8) :: gs       !Canopy conductance (molCO2 m-2 s-1)
      real(r_8) :: D1       !sqrt(kPA)
      real(r_8) :: vapour_p_d
      ! +++ BC +++
      real(r_8) :: conv_factor ! RT/P conversion factor (m s-1 per mol m-2 s-1)
      ! +++ BC +++

      ! +++ BC +++
      ! Physical constants (to calculate the conversion factor)
      real(r_8), parameter :: R_gas = 8.314D0    ! J mol-1 K-1 ~ universal gas constant
      real(r_8), parameter :: P_atm = 101325.0D0 ! Pa
      ! +++ BC +++

      vapour_p_d = vpd_in
      ! Assertions
      if(vpd_in .le. 0.0) vapour_p_d = 0.001
      if(vpd_in .gt. 4.0) vapour_p_d = 4.0

      ! +++ BC +++
      ! Conversion factor mol m-2 s-1 -> m s-1 using real temperature (input)
      ! gs[m/s] = gs[mol/m2/s] * RT/P  (Jones 1992; von Caemmerer 2000)
      conv_factor = R_gas * (real(temp, r_8) + 273.15D0) / P_atm
      ! +++ BC +++
   
      D1 = sqrt(vapour_p_d)


      gs_aux(:) = 0.003 + 1.6D0 * (1.0D0 + (g1/D1)) * ((f1_in(:) * 1.0e6)/ca) ! mol m-2 s-1
      gs = sum(gs_aux(:))
      ! +++ BC +++
      gs = gs * conv_factor ! convert from mol m-2 s-1 to m s-1
      ! +++ BC +++
      !gs = gs * (0.02520) !(1.0D0 / 44.6D0)! convrt from  mol/m²/s to m s-1
      rc2_in = real( 1.0D0 / gs, r_8)  !  s m-1

      if(rc2_in .ge. rcmax) rc2_in = rcmax
      if(rc2_in .lt. rcmin) rc2_in = rcmin

   end function canopy_resistence

   !=================================================================
   !=================================================================

   function stomatal_conductance(vpd_in,f1_in,g1,ca) result(gs)
    ! return stomatal resistence based on Medlyn et al. 2011a
    ! Coded by Helena Alves do Prado

    use types, only: r_8

    !implicit none

    real(r_8),dimension(3),intent(in) :: f1_in    !Photosynthesis (molCO2/m2/s)
    real(r_8),intent(in) :: vpd_in   !hPa
    real(r_8),intent(in) :: g1       ! model m (slope) (sqrt(kPa))
    real(r_8),intent(in) :: ca
    real(r_8) :: gs       !Canopy conductance (molCO2 m-2 s-1)
    !     Internal
    !     --------
    real(r_8) :: D1       !sqrt(kPA)
    real(r_8) :: vapour_p_d
    real(r_8),dimension(3) :: gs_aux

    vapour_p_d = vpd_in
    ! Assertions
    if(vpd_in .le. 0.0) vapour_p_d = 0.001
    if(vpd_in .gt. 4.0) vapour_p_d = 4.0
    ! print *, 'vpd going mad in canopy_resistence'
    ! stop
    ! endif

    D1 = sqrt(vapour_p_d)
    gs_aux(:) = 1.6D0 * (1.0D0 + (g1/D1)) * (f1_in(:)/ca) !mol m-2 s-1
    gs = sum(gs_aux(:))
 end function stomatal_conductance

 !=================================================================
 !=================================================================

   function water_ue(a, g, p0, vpd,temp) result(wue)
      use types
      !implicit none
      real(r_8),dimension(3),intent(in) :: a
      real(r_8),intent(in) :: g, p0, vpd
      ! +++ BC +++
      real(r_8),intent(in) :: temp     ! Air temperature (°C)
      ! +++ BC +++
      ! a = assimilacao; g = resistencia; p0 = pressao atm; vpd = vpd
      real(r_8) :: wue

      real(r_8) :: g_in, p0_in, e_in
      real(r_8) :: a_aux

      ! +++ BC +++
      real(r_8) :: conv_factor ! RT/P_atm (m s-1 per mol m-2 s-1)

      ! Physical constants
      real(r_8), parameter :: R_gas = 8.314    ! J mol-1 K-1
      real(r_8), parameter :: P_atm = 101325.0 ! Pa - standard atmosphere for unit conversion
      ! +++ BC +++

      ! p0_in must be calculated first (used both in conv_factor context and e_in)
      p0_in = p0 / 10. ! convertendo pressao atm (mbar/hPa) em kPa

      ! +++ BC 
      ! Conversion factor m s-1 -> mol m-2 s-1 using real temperature
      ! This is the INVERSE of RT/P: P/(RT)
      ! g[mol/m2/s] = g[m/s] * P/(RT)  (Jones 1992; von Caemmerer 2000)
      ! At 25°C: P/(RT) = 101325 / (8.314 * 298.15) = 40.90 mol m-3
      conv_factor = P_atm / (R_gas * (temp + 273.15))
      ! +++ BC +++

      g_in = (1.0D0/g) * conv_factor ! convertendo a resistencia (s m-1) em condutancia mol m-2 s-1
      !p0_in = p0 /10. ! convertendo pressao atm (mbar/hPa) em kPa

      !g_in = (1./g) * 40.87 ! convertendo a resistencia (s m-1) em condutancia mol m-2 s-1
      e_in = g_in * (vpd/p0_in) ! calculando transpiracao mol H20 m-2 s-1

      a_aux = sum(a(:))
      if(a_aux .eq. 0 .or. e_in .eq. 0) then
         wue = 0
      else
         wue = real(a_aux, kind=r_8)/e_in
      endif
   end function water_ue


 !=================================================================
 !=================================================================

   function transpiration(g, p0, vpd, unit,temp) result(e)
      use types
      !implicit none
      real(r_8),intent(in) :: g, p0, vpd
      integer(i_4), intent(in) :: unit
      ! +++ BC +++
      real(r_8),intent(in) :: temp     ! Air temperature (°C)
      ! +++ BC +++
      ! g = resistencia estomatica s m-1; p0 = pressao atm (mbar == hPa); vpd = vpd (kPa)
      real(r_8) :: e

      real(r_8) :: g_in, p0_in, e_in

      ! +++ BC +++
      real(r_8) :: conv_factor ! RT/P_atm (m s-1 per mol m-2 s-1)

      ! Physical constants
      real(r_8), parameter :: R_gas = 8.314    ! J mol-1 K-1
      real(r_8), parameter :: P_atm = 101325.0 ! Pa - standard atmosphere for unit conversion
      ! +++ BC +++

      ! p0_in calculated first
      p0_in = p0 / 10.0D0 ! convertendo pressao atm (mbar/hPa) em kPa

      ! Conversion factor m s-1 -> mol m-2 s-1 using real temperature
      ! This is the INVERSE of RT/P: P/(RT)
      ! g[mol/m2/s] = g[m/s] * P/(RT)  (Jones 1992; von Caemmerer 2000)
      ! At 25°C: P/(RT) = 101325 / (8.314 * 298.15) = 40.90 mol m-3
      conv_factor = P_atm / (R_gas * (temp + 273.15))

      g_in = (1.0D0/g) * conv_factor ! convertendo a resistencia (s m-1) (m s-1) em condutancia mol m-2 s-1

      !g_in = (1./g) * 44.6 ! convertendo a resistencia (s m-1) (m s-1) em condutancia mol m-2 s-1

      e_in = g_in * (vpd/p0_in) ! calculando transpiracao mol H20 m-2 s-1

      if(unit .eq. 1) then
         e = e_in
         return
      else
         e = 18.0D0 * e_in * 1.0D-3    ! g m-2 s-1 * 1d-3  == Kg m-2 s-1  == mm s-1
      endif
   end function transpiration


   !=================================================================
   !=================================================================

   function vapor_p_defcit(t,rh) result(vpd_0)
      use types
      !implicit none

      real(r_8),intent(in) :: t
      real(r_8),intent(in) :: rh

      real(r_8) :: es
      real(r_8) :: vpd_ac
      real(r_8) :: vpd_0

      ! ext func
      !real(r_8) :: tetens

      es = tetens(t)

      !     delta_e = es*(1. - ur)
      !VPD-REAL = Actual vapor pressure
      vpd_ac = es * rh       ! RESULT in hPa == mbar! we want kPa (DIVIDE by 10.)
      !Vapor Pressure Deficit
      vpd_0 = (es - vpd_ac) / 10.0D0
   end function vapor_p_defcit

!=================================================================
!=================================================================

   subroutine realized_npp(pot_npp_pool, nupt_pot, available_n,&
      &  rnpp, nl)

      use types
      implicit none
      real(r_8), intent(in) :: pot_npp_pool ! POTENTIAL NPP (POOL - leaf, root or wood)
      real(r_8), intent(in) :: nupt_pot     ! POTENTIAL UPTAKE OF NUTRIENT(N/P)for each pool
      real(r_8), intent(in) :: available_n  ! AVAILABLE NUTRIENTS FOR GROWTH weighted for each pool

      real(r_8), intent(out) :: rnpp        ! REALIZED NPP
      logical(l_1), intent(out) :: nl       ! IS LIMITED?

      ! NUTRIENT LIMITED NPP TO(CVEGpool):
      if (available_n .ge. nupt_pot) then
         ! THere is NO LIMITATION in this case
         nl = .false.
         ! GROWTH IS ACCOMPLISHED (all npp can go to the CVEG pool)
         rnpp = pot_npp_pool
      else
         ! NPP OF THIS POOL IS LIMITED BY Nutrient X
         ! In this case the realized NPP for the pool is smaller than the Potential POOL
         nl = .true.
         ! ACOMPLISHED NPP
         rnpp = max( 0.0D0, (available_n * pot_npp_pool) / nupt_pot)
      endif

      end subroutine realized_npp

   !=================================================================
   !=================================================================
   ! def nrubisco(leaf_t, n_in):
      ! from math import e

      ! tl = e**(-(leaf_t + 1.03)) + 0.08

      ! return tl * (n_in * 0.7)
   function nrubisco(leaf_t,n_in) result(nb)
      use types
      real(r_8), intent(in) :: leaf_t
      real(r_8), intent(in) :: n_in
      real(r_8) :: nb, tl
      real(r_8) :: e = 2.718281828459045D0

      tl = e**(-(leaf_t + 1.2)) + 0.04

      nb = tl * n_in

   end function nrubisco

   !=================================================================
   !=================================================================
   function vcmax_a(npa, ppa, sla) result(vcmaxd)
      ! TESTING eq.1 / Fig 5 Domingues et al. 2010
      real(r_8), intent(in) :: npa       ! N mg g-1
      real(r_8), intent(in) :: ppa       ! P mg g-1
      real(r_8), intent(in) :: sla      ! m2(Leaf) g(C)-1

      
      real(r_8) :: vcmaxd !mol m⁻² s⁻¹
      
      real(r_8), parameter :: alpha_n = -1.16D0,&
                              nu_n    = 0.70D0,&
                              alpha_p = -0.30D0,&
                              nu_p    = 0.85D0
                              
      real(r_8) :: ndw, pdw, lma, nlim, plim, vcmax_dw
      
      ndw = npa
      pdw = ppa

      lma = sla ** (-1) ! g/m2

      ! CALCULATE VCMAX
      nlim = alpha_n + nu_n * dlog10(ndw)  ! + (sigma_n * dlog10(sla))
      plim = alpha_p + nu_p * dlog10(pdw)  ! + (sigma_p * dlog10(sla))
      
      vcmax_dw = min(10**nlim, 10**plim) ! log10(vcmax_dw) in µmol g⁻¹ s⁻¹
      vcmaxd = vcmax_dw * lma * 1.0D-6 ! Multiply by LMA to have area values and 1d-6 to mol m-2 s-1

   end function vcmax_a

   !=================================================================
   !=================================================================
   function vcmax_a1(npa, ppa, sla) result(vcmaxd)
      ! TESTING
      real(r_8), intent(in) :: npa   ! N g m-2
      real(r_8), intent(in) :: ppa,sla   ! P g m-2 / m2 g-1

      
      real(r_8) :: vcmaxd !mol m⁻² s⁻¹

      ! UNITS = LMA Domingues = cm2 g-1 (SLA CAETE = m² g⁻¹)
      ! Dry weight -> mg g⁻¹
      
      real(r_8), parameter :: alpha_n = -1.56D0,&
                              nu_n    = 0.43D0,&
                              alpha_p = -0.80D0,&
                              nu_p    = 0.45D0,&
                              sigma_n = 0.37D0,&
                              sigma_p = 0.25D0
                              
      real(r_8) :: ndw, pdw, lma, nlim, plim, vcmax_dw
      
      ndw = npa
      pdw = ppa

      lma = sla ** (-1) ! g/m2

      ! CALCULATE VCMAX
      nlim = alpha_n + nu_n * dlog10(ndw)  + (sigma_n * dlog10(sla))
      plim = alpha_p + nu_p * dlog10(pdw)  + (sigma_p * dlog10(sla))
      
      vcmax_dw = min(10**nlim, 10**plim) ! log10(vcmax_dw) in µmol g⁻¹ s⁻¹
      vcmaxd = vcmax_dw * lma

   end function vcmax_a1

   !=================================================================
   !=================================================================
   function vcmax_b(npa) result(vcmaxd)
      ! TESTING Domingues f
      real(r_8), intent(in) :: npa   ! N g m-2
      ! real(r_8), intent(in) :: ppa   ! P g m-2

      
      real(r_8) :: vcmaxd !mol m⁻² s⁻¹

      real(r_8), parameter :: a = 1.57D0 ,&
                              b = 0.55D0                             
      real(r_8) :: ndw

      ! CALCULATE VCMAX
      ndw = a + (b * dlog10(npa)) 
      vcmaxd = 10**ndw * 1D-6 


   end function vcmax_b
   !=================================================================
   !=================================================================

   ! [LIGHT COMPETITION SCHEME] ~ B. Cardeli (2026-03-25)
   ! contact: <barbara.r.cardeli ( at ) gmail.com>
   ! Logic handled in "budget.f90". "Photosynthesis rate" inputs:
   ! - linc_layer: incident radiation per vertical layer
   ! - nl_shared: layer count (from max_height)
   ! - lsize_shared: (layer thickness/size in meters)
   ! Simplified LIGHT COMPETITION block: Subroutine now maps PFT to its 
   ! respective layer and fetches linc_layer values directly.

   subroutine photosynthesis_rate(c_atm, temp,p0,ipar,sla,leaf_turnover,c4,nbio,pbio,&
        & cleaf,cawood1,height1,linc_layer,nl_shared,lsize_shared,f1ab,vm, amax,&
        & f1ab_sun, f1ab_shade, rh)

      ! f1ab_sun and f1ab_shade: 24 h mean gross assimilation of the sunlit and
      ! shaded leaves (mol CO2 m-2 of leaf s-1), integrated over the day (see
      ! [SUN/SHADE] and [DIURNAL] below). f1ab = f1ab_sun, used for the canopy
      ! resistance and the water stress.

      ! f1ab SCALAR returns instantaneous photosynthesis rate at leaf level (molCO2/m2/s)
      ! vm SCALAR Returns maximum carboxilation Rate (Vcmax) (molCO2/m2/s)
      use types
      use global_par
      use photo_par
      ! implicit none
      ! I
      real(r_8),intent(in) :: temp  ! temp °C
      real(r_8),intent(in) :: p0    ! atm Pressure hPa
      real(r_8),intent(in) :: ipar  ! mol Photons m-2 s-1
      real(r_8),intent(in) :: nbio, c_atm  ! mg g-1, ppm
      real(r_8),intent(in) :: pbio  ! mg g-1
      real(r_8),intent(in) :: rh    ! relative humidity (0-1)
      ! logical(l_1),intent(in) :: ll ! is light limited?
      integer(i_4),intent(in) :: c4 ! is C4 Photosynthesis pathway?
      real(r_8),intent(in) :: sla
      real(r_8),intent(in) :: leaf_turnover   ! Leaf longevity (years)
      real(r_8),intent(in) :: height1
      real(r_8),intent(in) :: cawood1
      real(r_8),dimension(3),intent(in) :: cleaf
      ! [LIGHT COMP] New inputs from budget.f90
      integer(i_4), intent(in) :: nl_shared
      real(r_8),    intent(in) :: lsize_shared
      real(r_8), dimension(nl_shared), intent(in) :: linc_layer

      ! O
      real(r_8),dimension(3),intent(out) :: f1ab ! Gross CO2 Assimilation Rate mol m-2 s-1
      real(r_8),intent(out) :: vm   ! PLS Vcmax mol m-2 s-1
      real(r_8),intent(out) :: amax ! light saturated PH rate
      ! [SUN/SHADE] New outputs: sun and shade leaf-level assimilation rates
      real(r_8),dimension(3),intent(out) :: f1ab_sun   ! mol m-2 s-1 - sun  leaves (I_sun = aux_ipar*p26)
      real(r_8),dimension(3),intent(out) :: f1ab_shade ! mol m-2 s-1 - shade leaves (I_shade attenuated)

      real(r_8) :: f2,f3            !Michaelis-Menten CO2/O2 constant (Pa)
      real(r_8) :: mgama,vm_in      !Photo-respiration compensation point (Pa)
      real(r_8) :: rmax, r
      real(r_8) :: ci
      real(r_8) :: jp1
      real(r_8) :: jp2
      real(r_8) :: jp
      real(r_8) :: jc
      real(r_8) :: jl
      real(r_8) :: je,jcl
      real(r_8) :: b,c,c2,b2,es,j1,j2
      real(r_8) :: delta, delta2,aux_ipar
      real(r_8) :: f1a

      ! new vars C4 PHOTOSYNTHESIS
      real(r_8) :: ipar1
      real(r_8) :: tk           ! (K)
      real(r_8) :: t25          ! tk at 25°C (K)
      real(r_8) :: kp
      real(r_8) :: dummy0, dummy1, dummy2
      real(r_8) :: vpm, v4m
      real(r_8) :: cm, cm0, cm1, cm2

      ! real(r_8) :: vm_nutri
      real(r_8) :: nbio2, pbio2  ! , cbio_aux
      ! real(r_8) :: nmgg, pmgg
      ! real(r_8) :: coeffa, coeffb

      ! [LIGHT COMP]
      integer(i_4) :: n  ! Layer localization counter/index

      ! [SUN/SHADE] and [DIURNAL] local variables
      real(r_8) :: lai_loc, sunlai_loc     ! LAI and sunlit LAI of this PLS
      real(r_8) :: i_now                   ! irradiance at the top of the PLS canopy (mol m-2 s-1)
      real(r_8) :: q_sun, q_sh             ! irradiance of the sunlit and shaded leaves (mol m-2 s-1)
      real(r_8) :: shape_day               ! diurnal shape factor of the irradiance
      integer(i_4), parameter :: nsteps = 12 ! points of the diurnal integration
      integer(i_4) :: k

      ! LEAF AGE EFFECT ON PHOTOSYNTHESIS
      ! ==========================================================
      real(r_8),dimension(3) :: umol_penalties = (/-0.4, 1.0, 0.6/) !Penalization in photosynthesis for each cohort, defined by Wu et al (2016) and Albert et al (2018)
      real(r_8),dimension(3) :: leaf_age
      real(r_8),dimension(3) :: penalization_by_age
      real(r_8) :: age_crit

      ! Sun/shade assimilation before leaf age effects
      real(r_8) :: f1_sun_base, f1_shade_base
      integer(i_4) :: i 

      age_crit = (leaf_turnover / 3.0D0) * 2.0D0

      leaf_age(1) = leaf_turnover * (1.0D0/12.0D0)
      leaf_age(2) = leaf_turnover * (1.0D0/2.0D0)
      leaf_age(3) = leaf_turnover * (5.0D0/6.0D0)

      do i = 1,3
         penalization_by_age(i) = leaf_age_factor(umol_penalties(i), age_crit, leaf_age(i))
      enddo
      !print*,'fa young',penalization_by_age(1)
      !print*,'fa mature',penalization_by_age(2)
      !print*,'fa old',penalization_by_age(3)
      ! ==========================================================

      nbio2 = nbio !nrubisco(leaf_turnover, nbio)
      pbio2 = pbio !nrubisco(leaf_turnover, pbio)
      aux_ipar = 0.0D0 !inicialize

      ! if (nbio2 .lt. 0.01D0) nbio2 = 0.01D0
      ! if (pbio2 .lt. 0.01D0) pbio2 = 0.01D0

      ! ! ! Calculation of reference carboxilation rate of rubisco
      ! !### WALKER et al. 2014
      ! vm_nutri = 3.946D0 + (0.921D0 * dlog(nbio2)) - (0.121D0 * dlog(pbio2))
      ! vm_nutri = vm_nutri + (0.282D0 * dlog(nbio2) * dlog(pbio2))
      ! vm = (dexp(vm_nutri)) * 1.0D-6 ! Vcmax convert µmol m-2 s-1 to mol m-2 s-1

      ! ! !### DOMINGUES et al. 2010
      ! cbio_aux = cbio
      ! if(cbio .le. 0.0D0) cbio_aux = 0.01D0

      ! nmgg = nbio2 / cbio_aux ! g(Nutrient) kg(Carbon)-1
      ! pmgg = pbio2 / cbio_aux ! g(Nutrient) kg(Carbon)-1
      
      ! coeffa = 1.57D0
      ! coeffb = 0.55D0

      ! vm_nutri = coeffa + (coeffb * dlog10(nbio2))

      ! vm = vcmax_a(nbio2, pbio2, spec_leaf_area(leaf_turnover)) ! 10**vm_nutri * 1D-6  !
      vm = vcmax_a(nbio2, pbio2, sla) ! 10**vm_nutri * 1D-6  ! 
      if(vm + 1 .eq. vm) vm = 1.0D-5 ! If Vc max is inf give it a low value
      if(vm .gt. p25) vm = p25

      ! Rubisco Carboxilation Rate - temperature dependence
      vm_in = (vm*2.0D0**(0.1D0*(temp-25.0D0)))/(1.0D0+exp(0.3D0*(temp-36.0)))
      if(vm_in + 1.0D0 .eq. vm_in) vm_in = p25 - 5.0D-5
      if(vm_in .gt. p25) vm_in = p25


      ! =====================================================================
      !          ++++++++++++    LIGHT COMPETITION     ++++++++++++
      !                  --- new structure (B.Cardeli) ---
      !        
      ! This subroutine receives linc_layer already calculated with the 
      ! aggregated LAI of ALL living PLS (calculated in budget.F90 and budget_allom.F9),
      ! and simply locates the current PLS's layer to read the correct incident light.
      ! =====================================================================
 
      ! Grass (awood = 0) sits at the forest floor (height = 0), inside canopy
      ! layer 1. linc_layer(1) already holds the light that survived Beer-Lambert
      ! extinction through every woody layer above (or the full ipar, if there is
      ! no woody canopy / light_comp is off) - so grass is shaded by the woody
      ! canopy exactly like a real understory, instead of always getting a fixed
      ! fraction of full sun regardless of canopy closure.
      if (cawood1 .eq. 0.0D0) then
         aux_ipar = linc_layer(1)

      else
         ![LIGH_COMP]
         ! Locates the PLS's layer and reads linc_layer
         ! aux_ipar = linc of the specific layer where the PLS is located
         ! (Light reaching that layer after extinction by the canopy layers above,
         !  pre-calculated in the budget.f90 loop using the full canopy profile)
         aux_ipar = real(ipar, r_8) ! default: topo do dossel
         do n = 1, nl_shared
            if (n .eq. 1) then
               if (lsize_shared * real(n, r_8) .ge. height1) then
                  aux_ipar = linc_layer(n)
                  exit 
               end if
            else
               if ((lsize_shared * real(n, r_8) .ge. height1) .and. &
                   (lsize_shared * real(n-1, r_8) .lt. height1)) then
                  aux_ipar = linc_layer(n)
                  exit 
               end if
            end if
         end do
      end if
 
      ! =====================================================================
      ! [LIGHT COMP] +++ END +++
      ! =====================================================================

      ! Leaf biochemistry (independent of irradiance)
      mgama = 0.0D0
      ci    = 0.0D0
      jc    = 0.0D0
      vpm   = 0.0D0
      cm    = 0.0D0
      kp    = 0.0D0
      if(c4 .eq. 0) then
         !====================-C3 PHOTOSYNTHESIS-===============================
         !Photo-respiration compensation point (Pa)
         mgama = p3/(p8*(p9**(p10*(temp-p11))))
         !Michaelis-Menten CO2 constant (Pa)
         f2 = p12*(p13**(p10*(temp-p11)))
         !Michaelis-Menten O2 constant (Pa)
         f3 = p14*(p15**(p10*(temp-p11)))
         !Saturation vapour pressure (hPa)
         es = real(tetens(temp), r_8)
         !Saturated mixing ratio (kg/kg)
         rmax = 0.622*(es/(p0-es))
         !Humidity deficit (kg/kg): saturated minus actual mixing ratio. It
         !reduces ci below its maximum ratio p19 (ci/ca = p19 with saturated air)
         r = max(0.0D0, rmax * (1.0D0 - rh))
         !Internal leaf CO2 partial pressure (Pa)
         ci = p19 * max(0.0D0, 1.0D0 - (r/p20)) * ((c_atm/9.901) - mgama) + mgama
         !Rubisco carboxilation limited photosynthesis rate (molCO2/m2/s)
         jc = vm_in*((ci-mgama)/(ci+(f2*(1.+(p3/f3)))))
      else
         !===========================-C4 PHOTOSYNTHESIS-=============================
         ! from Chen et al. 1994
         tk = temp + 273.15           ! K
         t25 = 273.15 + 25.0          ! K
         kp = kp25 * (2.1**(0.1*(tk-t25))) ! ppm
         !maximum PEPcarboxylase rate Arrhenius eq. (Dependence on temperature)
         dummy1 = 1.0 + exp((s_vpm * t25 - h_vpm)/(r_vpm * t25))
         dummy2 = 1.0 + exp((s_vpm * tk - h_vpm)/(r_vpm * tk))
         dummy0 = dummy1 / dummy2
         vpm =  vpm25 * exp((-e_vpm/r_vpm) * (1.0D0/tk - 1.0D0/t25)) * dummy0
         ! [CO2] mesophyl
         cm0 = 1.674D0 - 6.1294D0 * 10.0D0**(-2) * temp
         cm1 = 1.1688D0 * 10.0D0**(-3) * temp ** 2
         cm2 = 8.8741D0 * 10.0D0**(-6) * temp ** 3
         cm = 0.7D0 * c_atm * ((cm0 + cm1 - cm2) / 0.73D0)
      endif
      ! Transport limited photosynthesis rate (molCO2/m2/s) (RuBP) (re)generation
      je = p7*vm_in

      ! [SUN/SHADE] Sunlit and shaded leaves (De Pury & Farquhar 1997).
      ! Sunlit leaves: irradiance per unit of sunlit leaf area = irradiance of the
      ! layer x beam extinction coefficient (p26). Shaded leaves: irradiance of the
      ! layer attenuated through the sunlit leaf area, I*exp(-p27*LAI_sun), with
      ! LAI_sun = (1 - exp(-p26*LAI))/p26 and kd = p27 (diffuse extinction).
      lai_loc    = leaf_area_index(cleaf(:), sla)
      sunlai_loc = (1.0D0 - exp(-p26 * lai_loc)) / p26

      ! [DIURNAL] aux_ipar is a 24 h mean. It is spread over a sinusoid of
      ! daylength_h hours (zero at night) and the leaf rates are averaged over
      ! the 24 h, so that light saturation around noon is accounted for.
      f1_sun_base   = 0.0D0
      f1_shade_base = 0.0D0
      do k = 1, nsteps
         shape_day = (pi/2.0D0) * (24.0D0/daylength_h) * sin(pi * (real(k, r_8) - 0.5D0) / real(nsteps, r_8))
         i_now  = aux_ipar * shape_day
         q_sun = p26 * i_now
         q_sh  = i_now * exp(-p27 * sunlai_loc)
         f1_sun_base   = f1_sun_base   + leaf_gross_rate(c4, q_sun, ci, mgama, jc, je, vpm, cm, kp)
         f1_shade_base = f1_shade_base + leaf_gross_rate(c4, q_sh,  ci, mgama, jc, je, vpm, cm, kp)
      enddo
      f1_sun_base   = f1_sun_base   / real(nsteps, r_8) * (daylength_h / 24.0D0)
      f1_shade_base = f1_shade_base / real(nsteps, r_8) * (daylength_h / 24.0D0)

      ! Apply leaf age effects only to woody PLSs
      if (cawood1 .gt. 0.0D0) then
         do i = 1,3
            f1ab_sun(i) = max(0.0D0, f1_sun_base * penalization_by_age(i))
            f1ab_shade(i) = max(0.0D0, f1_shade_base * penalization_by_age(i))
         enddo
      else
         ! Grasses: no leaf age penalization
         f1ab_sun(:) = max(0.0D0, f1_sun_base)
         f1ab_shade(:) = max(0.0D0, f1_shade_base)
      endif

      !print*,'SUN base:',f1_sun_base
      !print*,'SHADE base:',f1_shade_base
      !> Sunlit photosynthesis (mol CO2 m-2 s-1)
      !print*,'SUN young:',f1ab_sun(1)
      !print*,'SUN mature:',f1ab_sun(2)
      !print*,'SUN old:',f1ab_sun(3)
      !> Shaded photosynthesis (mol CO2 m-2 s-1)
      !print*,'SHADE young:',f1ab_shade(1)
      !print*,'SHADE mature:',f1ab_shade(2)
      !print*,'SHADE old:',f1ab_shade(3)

      f1ab(:) = f1ab_sun(:)
      ! light limited rate of the sunlit leaves at the daily mean irradiance (diagnostic)
      amax = leaf_gross_rate(c4, p26 * aux_ipar, ci, mgama, jc, je, vpm, cm, kp)

   end subroutine photosynthesis_rate

   !=================================================================
   !=================================================================

   ! Version of photosynthesis_rate used only by the allometric version
   ! (prod_allom). It differs only in the internal CO2 (ci) of C3 leaves, which
   ! is derived from the Medlyn conductance (note [N4]); photosynthesis_rate is
   ! kept unchanged for the classic version.
   subroutine photosynthesis_rate_allom(c_atm, temp,p0,ipar,sla,leaf_turnover,c4,nbio,pbio,&
        & cleaf,cawood1,height1,linc_layer,nl_shared,lsize_shared,f1ab,vm, amax,&
        & f1ab_sun, f1ab_shade, rh, g1, vpd)

      ! f1ab_sun and f1ab_shade: 24 h mean gross assimilation of the sunlit and
      ! shaded leaves (mol CO2 m-2 of leaf s-1), integrated over the day (see
      ! [SUN/SHADE] and [DIURNAL] below). f1ab = f1ab_sun, used for the canopy
      ! resistance and the water stress.

      ! f1ab SCALAR returns instantaneous photosynthesis rate at leaf level (molCO2/m2/s)
      ! vm SCALAR Returns maximum carboxilation Rate (Vcmax) (molCO2/m2/s)
      use types
      use global_par
      use photo_par
      ! implicit none
      ! I
      real(r_8),intent(in) :: temp  ! temp °C
      real(r_8),intent(in) :: p0    ! atm Pressure hPa
      real(r_8),intent(in) :: ipar  ! mol Photons m-2 s-1
      real(r_8),intent(in) :: nbio, c_atm  ! mg g-1, ppm
      real(r_8),intent(in) :: pbio  ! mg g-1
      real(r_8),intent(in) :: rh    ! relative humidity (0-1)
      real(r_8),intent(in) :: g1    ! Medlyn et al. (2011) slope parameter (kPa**0.5)
      real(r_8),intent(in) :: vpd   ! vapour pressure deficit (kPa)
      ! logical(l_1),intent(in) :: ll ! is light limited?
      integer(i_4),intent(in) :: c4 ! is C4 Photosynthesis pathway?
      real(r_8),intent(in) :: sla
      real(r_8),intent(in) :: leaf_turnover   ! Leaf longevity (years)
      real(r_8),intent(in) :: height1
      real(r_8),intent(in) :: cawood1
      real(r_8),dimension(3),intent(in) :: cleaf
      ! [LIGHT COMP] New inputs from budget.f90
      integer(i_4), intent(in) :: nl_shared
      real(r_8),    intent(in) :: lsize_shared
      real(r_8), dimension(nl_shared), intent(in) :: linc_layer

      ! O
      real(r_8),dimension(3),intent(out) :: f1ab ! Gross CO2 Assimilation Rate mol m-2 s-1
      real(r_8),intent(out) :: vm   ! PLS Vcmax mol m-2 s-1
      real(r_8),intent(out) :: amax ! light saturated PH rate
      ! [SUN/SHADE] New outputs: sun and shade leaf-level assimilation rates
      real(r_8),dimension(3),intent(out) :: f1ab_sun   ! mol m-2 s-1 - sun  leaves (I_sun = aux_ipar*p26)
      real(r_8),dimension(3),intent(out) :: f1ab_shade ! mol m-2 s-1 - shade leaves (I_shade attenuated)

      real(r_8) :: f2,f3            !Michaelis-Menten CO2/O2 constant (Pa)
      real(r_8) :: mgama,vm_in      !Photo-respiration compensation point (Pa)
      real(r_8) :: rmax, r
      real(r_8) :: ci
      real(r_8) :: d_ci             ! VPD used for ci (kPa)
      real(r_8) :: jp1
      real(r_8) :: jp2
      real(r_8) :: jp
      real(r_8) :: jc
      real(r_8) :: jl
      real(r_8) :: je,jcl
      real(r_8) :: b,c,c2,b2,es,j1,j2
      real(r_8) :: delta, delta2,aux_ipar
      real(r_8) :: f1a

      ! new vars C4 PHOTOSYNTHESIS
      real(r_8) :: ipar1
      real(r_8) :: tk           ! (K)
      real(r_8) :: t25          ! tk at 25°C (K)
      real(r_8) :: kp
      real(r_8) :: dummy0, dummy1, dummy2
      real(r_8) :: vpm, v4m
      real(r_8) :: cm, cm0, cm1, cm2

      ! real(r_8) :: vm_nutri
      real(r_8) :: nbio2, pbio2  ! , cbio_aux
      ! real(r_8) :: nmgg, pmgg
      ! real(r_8) :: coeffa, coeffb

      ! [LIGHT COMP]
      integer(i_4) :: n  ! Layer localization counter/index

      ! [SUN/SHADE] and [DIURNAL] local variables
      real(r_8) :: lai_loc, sunlai_loc     ! LAI and sunlit LAI of this PLS
      real(r_8) :: i_now                   ! irradiance at the top of the PLS canopy (mol m-2 s-1)
      real(r_8) :: q_sun, q_sh             ! irradiance of the sunlit and shaded leaves (mol m-2 s-1)
      real(r_8) :: shape_day               ! diurnal shape factor of the irradiance
      integer(i_4), parameter :: nsteps = 12 ! points of the diurnal integration
      integer(i_4) :: k

      ! LEAF AGE EFFECT ON PHOTOSYNTHESIS
      ! ==========================================================
      real(r_8),dimension(3) :: umol_penalties = (/-0.4, 1.0, 0.6/) !Penalization in photosynthesis for each cohort, defined by Wu et al (2016) and Albert et al (2018)
      real(r_8),dimension(3) :: leaf_age
      real(r_8),dimension(3) :: penalization_by_age
      real(r_8) :: age_crit

      ! Sun/shade assimilation before leaf age effects
      real(r_8) :: f1_sun_base, f1_shade_base
      integer(i_4) :: i 

      age_crit = (leaf_turnover / 3.0D0) * 2.0D0

      leaf_age(1) = leaf_turnover * (1.0D0/12.0D0)
      leaf_age(2) = leaf_turnover * (1.0D0/2.0D0)
      leaf_age(3) = leaf_turnover * (5.0D0/6.0D0)

      do i = 1,3
         penalization_by_age(i) = leaf_age_factor(umol_penalties(i), age_crit, leaf_age(i))
      enddo
      !print*,'fa young',penalization_by_age(1)
      !print*,'fa mature',penalization_by_age(2)
      !print*,'fa old',penalization_by_age(3)
      ! ==========================================================

      nbio2 = nbio !nrubisco(leaf_turnover, nbio)
      pbio2 = pbio !nrubisco(leaf_turnover, pbio)
      aux_ipar = 0.0D0 !inicialize

      ! if (nbio2 .lt. 0.01D0) nbio2 = 0.01D0
      ! if (pbio2 .lt. 0.01D0) pbio2 = 0.01D0

      ! ! ! Calculation of reference carboxilation rate of rubisco
      ! !### WALKER et al. 2014
      ! vm_nutri = 3.946D0 + (0.921D0 * dlog(nbio2)) - (0.121D0 * dlog(pbio2))
      ! vm_nutri = vm_nutri + (0.282D0 * dlog(nbio2) * dlog(pbio2))
      ! vm = (dexp(vm_nutri)) * 1.0D-6 ! Vcmax convert µmol m-2 s-1 to mol m-2 s-1

      ! ! !### DOMINGUES et al. 2010
      ! cbio_aux = cbio
      ! if(cbio .le. 0.0D0) cbio_aux = 0.01D0

      ! nmgg = nbio2 / cbio_aux ! g(Nutrient) kg(Carbon)-1
      ! pmgg = pbio2 / cbio_aux ! g(Nutrient) kg(Carbon)-1
      
      ! coeffa = 1.57D0
      ! coeffb = 0.55D0

      ! vm_nutri = coeffa + (coeffb * dlog10(nbio2))

      ! vm = vcmax_a(nbio2, pbio2, spec_leaf_area(leaf_turnover)) ! 10**vm_nutri * 1D-6  !
      vm = vcmax_a(nbio2, pbio2, sla) ! 10**vm_nutri * 1D-6  ! 
      if(vm + 1 .eq. vm) vm = 1.0D-5 ! If Vc max is inf give it a low value
      if(vm .gt. p25) vm = p25

      ! Rubisco Carboxilation Rate - temperature dependence
      vm_in = (vm*2.0D0**(0.1D0*(temp-25.0D0)))/(1.0D0+exp(0.3D0*(temp-36.0)))
      if(vm_in + 1.0D0 .eq. vm_in) vm_in = p25 - 5.0D-5
      if(vm_in .gt. p25) vm_in = p25


      ! =====================================================================
      !          ++++++++++++    LIGHT COMPETITION     ++++++++++++
      !                  --- new structure (B.Cardeli) ---
      !        
      ! This subroutine receives linc_layer already calculated with the 
      ! aggregated LAI of ALL living PLS (calculated in budget.F90 and budget_allom.F9),
      ! and simply locates the current PLS's layer to read the correct incident light.
      ! =====================================================================
 
      ! Grass (awood = 0) sits at the forest floor (height = 0), inside canopy
      ! layer 1. linc_layer(1) already holds the light that survived Beer-Lambert
      ! extinction through every woody layer above (or the full ipar, if there is
      ! no woody canopy / light_comp is off) - so grass is shaded by the woody
      ! canopy exactly like a real understory, instead of always getting a fixed
      ! fraction of full sun regardless of canopy closure.
      if (cawood1 .eq. 0.0D0) then
         aux_ipar = linc_layer(1)

      else
         ![LIGH_COMP]
         ! Locates the PLS's layer and reads linc_layer
         ! aux_ipar = linc of the specific layer where the PLS is located
         ! (Light reaching that layer after extinction by the canopy layers above,
         !  pre-calculated in the budget.f90 loop using the full canopy profile)
         aux_ipar = real(ipar, r_8) ! default: topo do dossel
         do n = 1, nl_shared
            if (n .eq. 1) then
               if (lsize_shared * real(n, r_8) .ge. height1) then
                  aux_ipar = linc_layer(n)
                  exit 
               end if
            else
               if ((lsize_shared * real(n, r_8) .ge. height1) .and. &
                   (lsize_shared * real(n-1, r_8) .lt. height1)) then
                  aux_ipar = linc_layer(n)
                  exit 
               end if
            end if
         end do
      end if
 
      ! =====================================================================
      ! [LIGHT COMP] +++ END +++
      ! =====================================================================

      ! Leaf biochemistry (independent of irradiance)
      mgama = 0.0D0
      ci    = 0.0D0
      jc    = 0.0D0
      vpm   = 0.0D0
      cm    = 0.0D0
      kp    = 0.0D0
      if(c4 .eq. 0) then
         !====================-C3 PHOTOSYNTHESIS-===============================
         !Photo-respiration compensation point (Pa)
         mgama = p3/(p8*(p9**(p10*(temp-p11))))
         !Michaelis-Menten CO2 constant (Pa)
         f2 = p12*(p13**(p10*(temp-p11)))
         !Michaelis-Menten O2 constant (Pa)
         f3 = p14*(p15**(p10*(temp-p11)))
         !Internal leaf CO2 partial pressure (Pa), consistent with the Medlyn
         !conductance used for transpiration: diffusion A = gs (ca - ci) / 1.6 with
         !gs = 1.6 (1 + g1/sqrt(D)) A / ca gives ci/ca = g1 / (g1 + sqrt(D))
         !(Medlyn et al. 2011, Eq. 13). D limited as in canopy_resistence.
         !See note [N4] at the end of this file.
         d_ci = min(max(vpd, 0.001D0), 4.0D0)
         ci = (c_atm/9.901) * g1 / (g1 + sqrt(d_ci))
         !Rubisco carboxilation limited photosynthesis rate (molCO2/m2/s)
         jc = vm_in*((ci-mgama)/(ci+(f2*(1.+(p3/f3)))))
      else
         !===========================-C4 PHOTOSYNTHESIS-=============================
         ! from Chen et al. 1994
         tk = temp + 273.15           ! K
         t25 = 273.15 + 25.0          ! K
         kp = kp25 * (2.1**(0.1*(tk-t25))) ! ppm
         !maximum PEPcarboxylase rate Arrhenius eq. (Dependence on temperature)
         dummy1 = 1.0 + exp((s_vpm * t25 - h_vpm)/(r_vpm * t25))
         dummy2 = 1.0 + exp((s_vpm * tk - h_vpm)/(r_vpm * tk))
         dummy0 = dummy1 / dummy2
         vpm =  vpm25 * exp((-e_vpm/r_vpm) * (1.0D0/tk - 1.0D0/t25)) * dummy0
         ! [CO2] mesophyl
         cm0 = 1.674D0 - 6.1294D0 * 10.0D0**(-2) * temp
         cm1 = 1.1688D0 * 10.0D0**(-3) * temp ** 2
         cm2 = 8.8741D0 * 10.0D0**(-6) * temp ** 3
         cm = 0.7D0 * c_atm * ((cm0 + cm1 - cm2) / 0.73D0)
      endif
      ! Transport limited photosynthesis rate (molCO2/m2/s) (RuBP) (re)generation
      je = p7*vm_in

      ! [SUN/SHADE] Sunlit and shaded leaves (De Pury & Farquhar 1997).
      ! Sunlit leaves: irradiance per unit of sunlit leaf area = irradiance of the
      ! layer x beam extinction coefficient (p26). Shaded leaves: irradiance of the
      ! layer attenuated through the sunlit leaf area, I*exp(-p27*LAI_sun), with
      ! LAI_sun = (1 - exp(-p26*LAI))/p26 and kd = p27 (diffuse extinction).
      lai_loc    = leaf_area_index(cleaf(:), sla)
      sunlai_loc = (1.0D0 - exp(-p26 * lai_loc)) / p26

      ! [DIURNAL] aux_ipar is a 24 h mean. It is spread over a sinusoid of
      ! daylength_h hours (zero at night) and the leaf rates are averaged over
      ! the 24 h, so that light saturation around noon is accounted for.
      f1_sun_base   = 0.0D0
      f1_shade_base = 0.0D0
      do k = 1, nsteps
         shape_day = (pi/2.0D0) * (24.0D0/daylength_h) * sin(pi * (real(k, r_8) - 0.5D0) / real(nsteps, r_8))
         i_now  = aux_ipar * shape_day
         q_sun = p26 * i_now
         q_sh  = i_now * exp(-p27 * sunlai_loc)
         f1_sun_base   = f1_sun_base   + leaf_gross_rate(c4, q_sun, ci, mgama, jc, je, vpm, cm, kp)
         f1_shade_base = f1_shade_base + leaf_gross_rate(c4, q_sh,  ci, mgama, jc, je, vpm, cm, kp)
      enddo
      f1_sun_base   = f1_sun_base   / real(nsteps, r_8) * (daylength_h / 24.0D0)
      f1_shade_base = f1_shade_base / real(nsteps, r_8) * (daylength_h / 24.0D0)

      ! Apply leaf age effects only to woody PLSs
      if (cawood1 .gt. 0.0D0) then
         do i = 1,3
            f1ab_sun(i) = max(0.0D0, f1_sun_base * penalization_by_age(i))
            f1ab_shade(i) = max(0.0D0, f1_shade_base * penalization_by_age(i))
         enddo
      else
         ! Grasses: no leaf age penalization
         f1ab_sun(:) = max(0.0D0, f1_sun_base)
         f1ab_shade(:) = max(0.0D0, f1_shade_base)
      endif

      !print*,'SUN base:',f1_sun_base
      !print*,'SHADE base:',f1_shade_base
      !> Sunlit photosynthesis (mol CO2 m-2 s-1)
      !print*,'SUN young:',f1ab_sun(1)
      !print*,'SUN mature:',f1ab_sun(2)
      !print*,'SUN old:',f1ab_sun(3)
      !> Shaded photosynthesis (mol CO2 m-2 s-1)
      !print*,'SHADE young:',f1ab_shade(1)
      !print*,'SHADE mature:',f1ab_shade(2)
      !print*,'SHADE old:',f1ab_shade(3)

      f1ab(:) = f1ab_sun(:)
      ! light limited rate of the sunlit leaves at the daily mean irradiance (diagnostic)
      amax = leaf_gross_rate(c4, p26 * aux_ipar, ci, mgama, jc, je, vpm, cm, kp)

   end subroutine photosynthesis_rate_allom

   !=================================================================
   !=================================================================

   function leaf_gross_rate(c4, q, ci, mgama, jc, je, vpm, cm, kp) result(f1)
      ! Gross leaf assimilation (mol CO2 m-2 s-1) for the irradiance absorbed
      ! per unit of leaf area q (mol photons m-2 s-1). C3: co-limitation of
      ! Rubisco (jc), light (jl) and transport (je). C4: PEP carboxylase/light
      ! (jcl, Chen et al. 1994) and transport (je).
      use types
      use photo_par

      integer(i_4), intent(in) :: c4
      real(r_8), intent(in) :: q, ci, mgama, jc, je, vpm, cm, kp
      real(r_8) :: f1

      real(r_8) :: jl, jp, jcl, ipar1, v4m, b, c, delta

      if (c4 .eq. 0) then
         !Light limited photosynthesis rate (molCO2/m2/s)
         jl = p4*(1.0D0-p5)*q*((ci-mgama)/(ci+(p6*mgama)))
         !Jp (minimum between jc and jl)
         b = (-1.0D0)*(jc+jl)
         c = jc*jl
         delta = max(0.0D0, (b**2)-4.0D0*a*c)
         jp = dmin1((-b-sqrt(delta))/(2.0D0*a), (-b+sqrt(delta))/(2.0D0*a))
         !Leaf level gross photosynthesis (minimum between jp and je)
         b = (-1.0D0)*(jp+je)
         c = jp*je
         delta = max(0.0D0, (b**2)-4.0D0*a2*c)
         f1 = dmin1((-b-sqrt(delta))/(2.0D0*a2), (-b+sqrt(delta))/(2.0D0*a2))
      else
         ipar1 = q * 1.0D6  ! µmol m-2 s-1
         ! actual PEPcarboxylase rate under ipar conditions
         v4m = (alphap * ipar1) / sqrt(1.0D0 + alphap**2 * ipar1**2 / vpm**2)
         ! When light or PEP carboxylase is limiting (Chen et al. 1994)
         jcl = ((v4m * cm) / (kp + cm)) * 1.0D-6
         ! Leaf level gross photosynthesis (minimum between jcl and je)
         b = (-1.0D0)*(jcl+je)
         c = jcl*je
         delta = max(0.0D0, (b**2)-4.0D0*a2*c)
         f1 = dmin1((-b-sqrt(delta))/(2.0D0*a2), (-b+sqrt(delta))/(2.0D0*a2))
      endif
      if (f1 .lt. 0.0D0) f1 = 0.0D0

   end function leaf_gross_rate

   !=================================================================
   !=================================================================

   subroutine spinup3(nppot,dt,cleafini,cfrootini,cawoodini)
      use types
      implicit none

      !parameters
      integer(kind=i_4),parameter :: ntl=36525

      ! inputs
      integer(kind=i_4) :: kk, k

      real(kind=r_8),intent(in) :: nppot
      real(kind=r_8),dimension(6),intent(in) :: dt
      ! intenal
      real(kind=r_8) :: sensitivity
      real(kind=r_8) :: nppot2
      ! outputs
      real(kind=r_8),intent(out) :: cleafini
      real(kind=r_8),intent(out) :: cawoodini
      real(kind=r_8),intent(out) :: cfrootini

      ! more internal
      real(kind=r_8),dimension(ntl) :: cleafi_aux
      real(kind=r_8),dimension(ntl) :: cfrooti_aux
      real(kind=r_8),dimension(ntl) :: cawoodi_aux

      real(kind=r_8) :: aux_leaf
      real(kind=r_8) :: aux_wood
      real(kind=r_8) :: aux_root
      real(kind=r_8) :: out_leaf
      real(kind=r_8) :: out_wood
      real(kind=r_8) :: out_root

      real(kind=r_8) :: aleaf  !npp percentage alocated to leaf compartment
      real(kind=r_8) :: aawood !npp percentage alocated to aboveground woody biomass compartment
      real(kind=r_8) :: afroot !npp percentage alocated to fine roots compartmentc
      real(kind=r_8) :: tleaf  !turnover time of the leaf compartment (yr)
      real(kind=r_8) :: tawood !turnover time of the aboveground woody biomass compartment (yr)
      real(kind=r_8) :: tfroot !turnover time of the fine roots compartment
      logical(kind=l_1) :: iswoody

      ! catch 'C turnover' traits
      tleaf  = dt(1)
      tawood = dt(2)
      tfroot = dt(3)
      aleaf  = dt(4)
      aawood = dt(5)
      afroot = dt(6)

      iswoody = aawood .gt. 0.0

      sensitivity = 1.001
      if(nppot .le. 0.0) goto 200
      nppot2 = nppot !/real(npls,kind=r_8)
      do k=1,ntl
         if (k.eq.1) then
            cleafi_aux (k) = aleaf * nppot2
            cawoodi_aux(k) = aawood * nppot2
            cfrooti_aux(k) = afroot * nppot2
         else
            aux_leaf = cleafi_aux(k-1) + (aleaf * nppot2)
            aux_wood = cawoodi_aux(k-1) + (aawood * nppot2)
            aux_root = cfrooti_aux(k-1) + (afroot * nppot2)

            out_leaf = aux_leaf - (cleafi_aux(k-1) / tleaf)
            out_wood = aux_wood - (cawoodi_aux(k-1) / tawood)
            out_root = aux_root - (cfrooti_aux(k-1) / tfroot)

            if(iswoody) then
               cleafi_aux(k) = max(0.0_r_8, out_leaf)
               cawoodi_aux(k) = max(0.0_r_8, out_wood)
               cfrooti_aux(k) = max(0.0_r_8, out_root)
            else
               cleafi_aux(k) = max(0.0_r_8, out_leaf)
               cfrooti_aux(k) = max(0.0_r_8, out_root)
               cawoodi_aux(k) = 0.0
            endif

            kk =  floor(k*0.66D0)
            if(iswoody) then
               if((cfrooti_aux(k)/cfrooti_aux(kk).lt.sensitivity).and.&
                    &(cleafi_aux(k)/cleafi_aux(kk).lt.sensitivity).and.&
                    &(cawoodi_aux(k)/cawoodi_aux(kk).lt.sensitivity)) then

                  cleafini = cleafi_aux(k) ! carbon content (kg m-2)
                  cfrootini = cfrooti_aux(k)
                  cawoodini = cawoodi_aux(k)
                  !  print *, 'woody exitet in', k
                  exit
               endif
            else
               if((cfrooti_aux(k)&
                    &/cfrooti_aux(kk).lt.sensitivity).and.&
                    &(cleafi_aux(k)/cleafi_aux(kk).lt.sensitivity)) then

                  cleafini = cleafi_aux(k) ! carbon content (kg m-2)
                  cfrootini = cfrooti_aux(k)
                  cawoodini = 0.0
                  !  print *, 'grass exitet in', k
                  exit
               endif
            endif
         endif
      enddo                  !nt
200   continue
   end subroutine spinup3

   ! ===========================================================
   ! ===========================================================

   subroutine spinup2(nppot,dt,cleafini,cfrootini,cawoodini)
      use types
      use global_par, only: ntraits,npls
      implicit none

      !parameters
      integer(kind=i_4),parameter :: ntl=36525

      ! inputs
      integer(kind=i_4) :: i6, kk, k

      real(kind=r_8),intent(in) :: nppot
      real(kind=r_8),dimension(ntraits, npls),intent(in) :: dt
      ! intenal
      real(kind=r_8) :: sensitivity
      real(kind=r_8) :: nppot2
      ! outputs
      real(kind=r_8),dimension(npls),intent(out) :: cleafini
      real(kind=r_8),dimension(npls),intent(out) :: cfrootini
      real(kind=r_8),dimension(npls),intent(out) :: cawoodini

      ! more internal
      real(kind=r_8),dimension(ntl) :: cleafi_aux
      real(kind=r_8),dimension(ntl) :: cfrooti_aux
      real(kind=r_8),dimension(ntl) :: cawoodi_aux

      real(kind=r_8) :: aux_leaf
      real(kind=r_8) :: aux_wood
      real(kind=r_8) :: aux_root
      real(kind=r_8) :: out_leaf
      real(kind=r_8) :: out_wood
      real(kind=r_8) :: out_root

      real(kind=r_8),dimension(npls) :: aleaf  !npp percentage alocated to leaf compartment
      real(kind=r_8),dimension(npls) :: aawood !npp percentage alocated to aboveground woody biomass compartment
      real(kind=r_8),dimension(npls) :: afroot !npp percentage alocated to fine roots compartmentc
      real(kind=r_8),dimension(npls) :: tleaf  !leaf residence time (yr) — from leaf_long(SLA)
      real(kind=r_8),dimension(npls) :: tawood !turnover time of the aboveground woody biomass compartment (yr)
      real(kind=r_8),dimension(npls) :: tfroot !turnover time of the fine roots compartment
      logical(kind=l_1) :: iswoody

      ! catch 'C turnover' traits
      ! tleaf derived from SLA via Sakschewsky et al. (2016) — consistent with allocation.f90
      do i6 = 1, npls
         tleaf(i6) = leaf_long(dt(18, i6)) / 12.0D0   ! leaf_long(mm²/mg) → months / 12 → years
      enddo
      tawood = dt(4,:)
      tfroot = dt(5,:)
      aleaf  = dt(6,:)
      aawood = dt(7,:)
      afroot = dt(8,:)

      sensitivity = 1.01
      if(nppot .le. 0.0) goto 200
      nppot2 = nppot !/real(npls,kind=r_8)
      do i6=1,npls
         iswoody = ((aawood(i6) .gt. 0.0) .and. (tawood(i6) .gt. 0.0))
         do k=1,ntl
            if (k .eq. 1) then
               cleafi_aux (k) =  aleaf(i6) * nppot2
               cawoodi_aux(k) = aawood(i6) * nppot2
               cfrooti_aux(k) = afroot(i6) * nppot2

            else
               aux_leaf = cleafi_aux(k-1) + (aleaf(i6) * nppot2)
               aux_wood = cawoodi_aux(k-1) + (aawood(i6) * nppot2)
               aux_root = cfrooti_aux(k-1) + (afroot(i6) * nppot2)

               out_leaf = aux_leaf - (cleafi_aux(k-1) / tleaf(i6))
               out_wood = aux_wood - (cawoodi_aux(k-1) / tawood(i6))
               out_root = aux_root - (cfrooti_aux(k-1) / tfroot(i6))

               if(iswoody) then
                   cleafi_aux(k) = max(0.0_r_8, out_leaf)
                  cawoodi_aux(k) = max(0.0_r_8, out_wood)
                  cfrooti_aux(k) = max(0.0_r_8, out_root)
               else
                  cleafi_aux(k) = max(0.0_r_8, out_leaf)
                  cawoodi_aux(k) = 0.0D0
                  cfrooti_aux(k) = max(0.0_r_8, out_root)
               endif

               kk =  floor(k*0.66)
               if(iswoody) then
                  if((cfrooti_aux(k)/cfrooti_aux(kk).lt.sensitivity).and.&
                       &(cleafi_aux(k)/cleafi_aux(kk).lt.sensitivity).and.&
                       &(cawoodi_aux(k)/cawoodi_aux(kk).lt.sensitivity)) then

                     cleafini(i6) = cleafi_aux(k) ! carbon content (kg m-2)
                     cfrootini(i6) = cfrooti_aux(k)
                     cawoodini(i6) = cawoodi_aux(k)
                     exit
                  endif
               else
                  if((cfrooti_aux(k)&
                       &/cfrooti_aux(kk).lt.sensitivity).and.&
                       &(cleafi_aux(k)/cleafi_aux(kk).lt.sensitivity)) then

                     cleafini(i6) = cleafi_aux(k) ! carbon content (kg m-2)
                     cfrootini(i6) = cfrooti_aux(k)
                     cawoodini(i6) = 0.0
                     exit
                  endif
               endif
            endif
         enddo                  !nt
      enddo                     !npls
200   continue
   end subroutine spinup2

  !===================================================================
  !===================================================================

    function m_resp(temp, ts,cl1_mr,cf1_mr,ca1_mr,&
        & n2cl,n2cw,n2cf,aawood_mr) result(rm)

      use types, only: r_8
      use global_par, only: sapwood
      !implicit none

      real(r_8), intent(in) :: temp, ts
      real(r_8), dimension(3), intent(in) :: cl1_mr
      real(r_8), intent(in) :: cf1_mr
      real(r_8), intent(in) :: ca1_mr
      real(r_8), intent(in) :: n2cl
      real(r_8), intent(in) :: n2cw
      real(r_8), intent(in) :: n2cf
      real(r_8), intent(in) :: aawood_mr
      real(r_8) :: rm

      real(r_8) :: cl_total
      real(r_8) :: csa, rm64, rml64
      real(r_8) :: rmf64, rms64
      real(r_8), parameter :: a1 = 25.0D0, a2 = 0.04D0

      !   Autothrophic respiration
      !   ========================
      !   Maintenance respiration (kgC/m2/yr) (based in Ryan 1991)

      ! sapwood carbon content (kgC/m2). X% of woody tissues (Pavlick, 2013)
      ! only for woody PLSs
      if(aawood_mr .gt. 0.0) then
         csa = sapwood * ca1_mr
         rms64 = ((n2cw * (csa * 1.0D3)) * a1 * dexp(a2 * temp))
      else
         rms64 = 0.0
      endif

      cl_total = sum(cl1_mr(:))
      rml64 = ((n2cl * (cl_total * 1.0D3)) * a1 * dexp(a2 * temp))

      rmf64 = ((n2cf * (cf1_mr * 1.0D3)) * a1 * dexp(a2 * ts))

      rm64 = (rml64 + rmf64 + rms64) * 1.0D-3

      rm = real(rm64,r_8)

      if (rm .lt. 0.0) then
         rm = 0.0
      endif

   end function m_resp

   function leaf_maint_resp(temp, cleaf, n2cl) result(rml)
      ! Leaf term of m_resp (Ryan 1991), kgC m-2 yr-1. Used by the allometric
      ! version only to obtain the leaf respiration Rd for the net assimilation
      ! of the Medlyn conductance (note [N7] in productivity.f90); the carbon
      ! balance still uses m_resp.
      use types, only: r_8
      real(r_8), intent(in) :: temp   ! air temperature (oC)
      real(r_8), dimension(3), intent(in) :: cleaf  ! leaf carbon (kgC m-2)
      real(r_8), intent(in) :: n2cl   ! leaf N:C (g g-1)
      real(r_8) :: rml

      real(r_8) :: cl_total
      real(r_8), parameter :: a1 = 25.0D0, a2 = 0.04D0   ! same as m_resp
      cl_total = sum(cleaf(:))
      rml = (n2cl * (cl_total * 1.0D3)) * a1 * dexp(a2 * temp) * 1.0D-3
      if (rml .lt. 0.0D0) rml = 0.0D0
   end function leaf_maint_resp


  !===================================================================
  !===================================================================

   function sto_resp(temp, sto_mr) result(rm)
    use types, only: r_8
    !implicit none

      real(r_8), intent(in) :: temp
      real(r_8), dimension(3), intent(in) :: sto_mr
      real(r_8) :: rm

      real(r_8) :: stoc,ston
      real(r_8), parameter :: a1 = 25.0D0, a2 = 0.04D0

    !   Autothrophic respiration
    !   ========================

    stoc = sto_mr(1)
    ston = sto_mr(2)
   !  print*, ston

    if(stoc .le. 0.0D0) then
       rm = 0.0D0
       return
    endif

    if(ston .lt. 0.0D0) then
      ston = 1.0D0/300.0D0
    else
      ston = ston/stoc
    endif

    rm = ((ston * stoc) * a1 * exp(a2 * temp))

    if (rm .lt. 0) then
       rm = 0.0
    endif
    return

 end function sto_resp


   !====================================================================
   !====================================================================

   function g_resp(beta_leaf,beta_awood, beta_froot,aawood_rg) result(rg)
      use types, only: r_8
      !implicit none

      real(r_8), intent(in) :: beta_leaf
      real(r_8), intent(in) :: beta_froot
      real(r_8), intent(in) :: beta_awood
      real(r_8), intent(in) :: aawood_rg
      real(r_8) :: rg

      real(r_8) :: rg64, rgl64, rgf64, rgs64
      real(r_8) :: a1,a2,a3

      !     Autothrophic respiration
      !     Growth respiration (KgC/m2/yr)(based in Ryan 1991; Sitch et al.
      !     2003; Levis et al. 2004)

      a1 = beta_leaf
      a2 = beta_froot
      a3 = beta_awood

      if(a1 .le. 0.0D0) a1 = 0.0D0
      if(a2 .le. 0.0D0) a2 = 0.0D0
      if(a3 .le. 0.0D0) a3 = 0.0D0

      rgl64 = 0.25D0 * a1
      rgf64 = 0.25D0 * a2

      if(aawood_rg .gt. 0.0D0) then
         rgs64 = 0.25D0 * a3
      else
         rgs64 = 0.0D0
      endif

      rg64 = rgl64 + rgf64 + rgs64

      rg = real(rg64,r_8)

      if (rg.lt.0) then
         rg = 0.0
      endif

   end function g_resp

   !====================================================================
   !====================================================================

   function tetens(t) result(es)
      ! returns Saturation Vapor Pressure (hPa), using Buck equation

      ! buck equation...references:
      ! http://www.hygrometers.com/wp-content/uploads/CR-1A-users-manual-2009-12.pdf
      ! Hartmann 1994 - Global Physical Climatology p.351
      ! https://en.wikipedia.org/wiki/Arden_Buck_equation#CITEREFBuck1996

      ! Buck AL (1981) New Equations for Computing Vapor Pressure and Enhancement Factor.
      !      J. Appl. Meteorol. 20:1527–1532.

      use types, only: r_8
      !implicit none

      real(r_8),intent( in) :: t
      real(r_8) :: es

      if (t .ge. 0.0D0) then
         es = 6.1121D0 * exp((18.729D0-(t/227.5D0))*(t/(257.87D0+t))) ! Arden Buck
         !es = es * 10 ! transform kPa in mbar == hPa
         return
      else
         es = 6.1115D0 * exp((23.036D0-(t/333.7D0))*(t/(279.82D0+t))) ! Arden Buck
         !es = es * 10 ! mbar == hPa ! mbar == hPa
         return
      endif

   end function tetens

   !====================================================================
   !====================================================================

   subroutine pft_area_frac(cleaf1, cfroot1, cawood1, awood,&
                          & ocp_coeffs, ocp_wood, run_pls, c_to_soil)
      use types, only: l_1, i_4, r_8
      use global_par, only: npls, cmin, sapwood
      !implicit none

      integer(kind=i_4),parameter :: npft = npls ! plss futuramente serao

      real(kind=r_8),dimension(3,npft),intent(in) :: cleaf1
      real(kind=r_8),dimension(npft),intent(in) :: cfroot1, cawood1, awood
      real(kind=r_8),dimension(npft),intent(out) :: ocp_coeffs
      logical(kind=l_1),dimension(npft),intent(out) :: ocp_wood
      integer(kind=i_4),dimension(npft),intent(out) :: run_pls
      real(kind=r_8), dimension(npls), intent(out) :: c_to_soil ! NOT IMPLEMENTED IN BUDGET
      logical(kind=l_1),dimension(npft) :: is_living
      real(kind=r_8),dimension(3,npft) :: cleaf
      real(kind=r_8),dimension(npft) :: cawood, cfroot
      real(kind=r_8),dimension(npft) :: total_biomass_pft,total_w_pft
      integer(kind=i_4) :: p,i
      integer(kind=i_4),dimension(1) :: max_index
      real(kind=r_8) :: total_biomass, total_wood
      integer(kind=i_4) :: five_percent

      total_biomass = 0.0D0
      total_wood = 0.0D0

      cleaf = cleaf1
      cfroot = cfroot1
      cawood = cawood1

      do p = 1, npft
         if(awood(p) .le. 0.0D0) then
            cawood(p) = 0.0D0
         endif
      enddo


      do p = 1,npft
         total_w_pft(p) = 0.0D0
         total_biomass_pft(p) = 0.0D0
         ocp_coeffs(p) = 0.0D0
         ocp_wood(p) = .false.
      enddo

      ! check for nan in cleaf cawood cfroot
      do p = 1,npft
         if(ieee_is_nan(cleaf(1,p))) cleaf(1,p) = 0.0D0
         if(ieee_is_nan(cleaf(2,p))) cleaf(2,p) = 0.0D0
         if(ieee_is_nan(cleaf(3,p))) cleaf(3,p) = 0.0D0
         if(ieee_is_nan(cfroot(p))) cfroot(p) = 0.0D0
         if(ieee_is_nan(cawood(p))) cawood(p) = 0.0D0
      enddo

      do p = 1,npft
         if(sum(cleaf(:,p)) .lt. cmin .and. cfroot(p) .lt. cmin) then
            is_living(p) = .false.
            c_to_soil(p) = sum(cleaf(:,p)) + cawood(p) + cfroot(p)
            cleaf(:,p) = 0.0D0
            cawood(p) = 0.0D0
            cfroot(p) = 0.0D0
         else
            is_living(p) = .true.
            c_to_soil(p) = 0.0D0
         endif
      enddo

      do p = 1,npft
         ! total_biomass_pft(p) = cleaf(p) + cfroot(p) + (sapwood * cawood(p)) ! only sapwood?
         total_biomass_pft(p) = sum(cleaf(:,p)) + cfroot(p) + cawood(p)
         total_biomass = total_biomass + total_biomass_pft(p)
         total_wood = total_wood + cawood(p)
         total_w_pft(p) = cawood(p)
      enddo

      !     grid cell occupation coefficients
      if(total_biomass .gt. 0.0D0) then
         do p = 1,npft
            ocp_coeffs(p) = total_biomass_pft(p) / total_biomass
            if(ocp_coeffs(p) .lt. 0.0D0) ocp_coeffs(p) = 0.0D0

            if(ocp_coeffs(p) .gt. 0.0D0 .and. is_living(p)) then
               run_pls(p) = 1
            else
               run_pls(p) = 0
            endif
            !if(isnan(ocp_coeffs(p))) ocp_coeffs(p) = 0.0
         enddo
      else
         do p = 1,npft
            ocp_coeffs(p) = 0.0D0
            run_pls(p) = 0
         enddo
      endif

      !     gridcell pft ligth limitation by wood content
      five_percent = nint(real(npft) * 0.05D0)
      if(five_percent .eq. 0) five_percent = 1
      if(five_percent .eq. 1) then
         if(total_wood .gt. 0.0) then
            max_index = maxloc(total_w_pft)
            i = max_index(1)
            ocp_wood(i) = .true.
         endif
      else
         do p = 1,five_percent
            if(total_wood .gt. 0.0D0) then
               max_index = maxloc(total_w_pft)
               i = max_index(1)
               total_w_pft(i) = 0.0D0
               ocp_wood(i) = .true.
            endif
         enddo
      endif

   end subroutine pft_area_frac

   !====================================================================
   !====================================================================

   subroutine pls_allometry (dt,cawood1,awood,height,diameter,&
      &crown_area)
      !Based in LPJ model (Smith et al., 2001; Sitch et al., 2003)

      use types
      use global_par

      integer(i_4),parameter :: npft = npls
      integer(i_4) :: p
      real(r_8),dimension(ntraits, npls),intent(in) :: dt
      real(r_8),dimension(npft),intent(in) :: cawood1, awood
      real(r_8),dimension(npft),intent(out) :: height, diameter, crown_area !fpc_ind, fpc_grid
      real(r_8),dimension(npft) :: cawood, dwood
      !5 = número de individuos arbitrário


      ! ============================
      dwood = dt(19,:)   ! wd_random (g/cm³) — dt(18) is sla_random, dt(19) is wood density
      cawood = cawood1
      ! crown_area_max now a global_par constant (see global.f90) so alloc3.f90
      ! can reuse the exact same ceiling
      ! ============================
    
      do p = 1, npft !INICIALIZE OUTPUTS VARIABLES
         height(p) = 0.0D0
         diameter(p) = 0.0D0
         crown_area(p) = 0.0D0
      enddo

      !PLS DIAMETER (in m.)
      do p = 1, npft !to grasses
         if(awood(p) .le. 0.0D0) then
            height(p) = 0.0D0 !in m.
            diameter(p) = 0.0D0 !in m.
            crown_area(p) = 0.0D0 !in m2.
            dwood(p) = 0.0D0
         else
            diameter(p) = (4*(cawood(p)*1.0D3)/(dwood(p)*1.0D6*pi*k_allom2))&
            &**(1.0D0/(2.0D0+k_allom3))
            height(p) = k_allom2*(diameter(p)**k_allom3)
            crown_area(p) = min(crown_area_max, k_allom1*(diameter(p)**krp))
         endif
      enddo
      
   end subroutine pls_allometry

   subroutine se_module (cleaf, cwood, cfroot, awood, csoil, co2_abs)

      use types 
      use global_par

      real(r_8), intent(in) :: awood
      real(r_8), dimension(3), intent(in) :: cleaf
      real(r_8), intent(in) :: cwood, cfroot, csoil
      real(r_8) :: biomass, carbon_soil !internal variable
      real(r_8) :: co2_abs

      real(r_8) :: cl_total

      !CO2_abs - Quantidade de CO2 absorvido (sequestrado) e estocado 
      !nos tecidos vegetais (caule, folha e raízes), no solo e na serrapilheira. 
      !SE de regulação climática - Service flow indicators (Burkhard et al., 2014)
      !Unidade: tCO2/ha/ano
      !*3,67 -> equivale ao peso molecular do CO2 determinado pela proporção de CO2 para C;
      !Para cada tonelada de C fixado na fitomassa, corresponde o equivalente a uma mitigação 
      !de 3,67 t de CO2 da atmosfera (Yu, 2004; Nishi et al., 2005).
      !Este valor é estimado dividindo o peso molecular do CO2 (44u - C: 12u; O2: 32u)
      !pelo peso molecular do C (12u). Ou seja, 44/12 = 3,67.
      !Outras refs: https://www.ecomatcher.com/how-to-calculate-co2-sequestration/
      !#:~:text=The%20atomic%20weight%20of%20Carbon,in%20the%20tree%20by%203.67. 

      carbon_soil = (csoil/1.0D3) !transfor to g/m2 to kg/m2
      cl_total = sum(cleaf(:))

      if (awood .le. 0.0D0) then
         biomass = (cl_total + cfroot + carbon_soil) !transfor kgC/m² -> t/ha in BUDGET.f90
         co2_abs = (biomass*3.67) !CO2 absorvido em t/ha
      else
         biomass = (cl_total + cwood + cfroot + carbon_soil) !transfor kgC/m² -> t/ha in BUDGET.f90
         co2_abs = (biomass*3.67) !CO2 absorvido em t/ha
      endif


   end subroutine se_module

end module photo


module water

  ! this module defines functions related to surface water balance
  implicit none
  private

  ! functions defined here:

  public ::              &
       wtt              ,&
       soil_temp        ,&
       soil_temp_sub    ,&
       penman           ,&
       evpot2           ,&
       equilibrium_evap ,&
       available_energy ,&
       runoff


contains

   !====================================================================
   !====================================================================

function wtt(t) result(es)
   ! returns Saturation Vapor Pressure (hPa), using Buck equation

   ! buck equation...references:
   ! http://www.hygrometers.com/wp-content/uploads/CR-1A-users-manual-2009-12.pdf
   ! Hartmann 1994 - Global Physical Climatology p.351
   ! https://en.wikipedia.org/wiki/Arden_Buck_equation#CITEREFBuck1996

   ! Buck AL (1981) New Equations for Computing Vapor Pressure and Enhancement Factor.
   !      J. Appl. Meteorol. 20:1527–1532.

   use types, only: r_8
   !implicit none

   real(r_8),intent( in) :: t
   real(r_8) :: es

   if (t .ge. 0.0D0) then
      es = 6.1121D0 * exp((18.729D0-(t/227.5D0))*(t/(257.87D0+t))) ! Arden Buck
      !es = es * 10 ! transform kPa in mbar == hPa
      return
   else
      es = 6.1115D0 * exp((23.036D0-(t/333.7D0))*(t/(279.82D0+t))) ! Arden Buck
      !es = es * 10 ! mbar == hPa ! mbar == hPa
      return
   endif

end function wtt

!====================================================================
!====================================================================

  !=================================================================
  !=================================================================

  subroutine soil_temp_sub(temp, tsoil)
  ! Calcula a temperatura do solo. Aqui vamos mudar no futuro!
  ! a tsoil deve ter relacao com a et realizada...
  ! a profundidade do solo (H) e o coef de difusao (DIFFU) devem ser
  ! variaveis (MAPA DE SOLO?; agua no solo?)
  use types
  use global_par
  !implicit none
  integer(i_4),parameter :: m = 1095

  real(r_8),dimension(m), intent( in) :: temp ! future __ make temps an allocatable array
  real(r_8), intent(out) :: tsoil

  ! internal vars

  integer(i_4) :: n, k
  real(r_8) :: t0 = 0.0
  real(r_8) :: t1 = 0.0

  tsoil = -9999.0

  do n=1,m !run to attain equilibrium
     k = mod(n,12)
     if (k.eq.0) k = 12
     t1 = (t0*exp(-1.0D0/tau) + (1.0D0 - exp(-1.0D0/tau)))*temp(k)
     tsoil = (t0 + t1)/2.0D0
     t0 = t1
  enddo
  end subroutine soil_temp_sub

  !=================================================================
  !=================================================================

  function soil_temp(t0,temp) result(tsoil)
    use types
    use global_par, only: h, tau, diffu
    !implicit none

    real(r_8),intent( in) :: temp
    real(r_8),intent( in) :: t0
    real(r_8) :: tsoil

    real(r_8) :: t1 = 0.0

    t1 = (t0*exp(-1.0D0/tau) + (1.0D0 - exp(-1.0D0/tau)))*temp
    tsoil = (t0 + t1)/2.0D0
  end function soil_temp

  !=================================================================
  !=================================================================

  function penman (spre,temp,ur,rn,rc2) result(evap)
    use types, only: r_8
    use global_par, only: rcmin, rcmax
    !implicit none


    real(r_8),intent(in) :: spre                 !Surface pressure (mbar)
    real(r_8),intent(in) :: temp                 !Temperature (°C)
    real(r_8),intent(in) :: ur                   !Relative humidity (0-1)
    real(r_8),intent(in) :: rn                   !Radiation balance (W/m2)
    real(r_8),intent(in) :: rc2                  !Canopy resistence (s/m)

    real(r_8) :: evap                            !Evapotranspiration (mm/day)
    !     Parameters
    !     ----------
    real(r_8) :: ra, h5, t1, t2, es, es1, es2, delta_e, delta
    real(r_8) :: gama, gama2


    ra = rcmin
    h5 = 0.0275               !mb-1

    !     Delta
    !     -----
    t1 = temp + 1.0D0
    t2 = temp - 1.0D0
    es1 = wtt(t1)       !Saturation partial pressure of water vapour at temperature T
    es2 = wtt(t2)

    delta = (es1-es2)/(t1-t2) !mbar/oC
    !
    !     Delta_e
    !     -------
    es = wtt (temp)
    delta_e = es*(1. - ur)    !mbar

   if ((delta_e.ge.(1.0D0/h5)-0.5D0).or.(rc2.ge.rcmax)) evap = 0.
   if ((delta_e.lt.(1.0D0/h5)-0.5D0).or.(rc2.lt.rcmax)) then
      !     Gama and gama2
      !     --------------
      gama  = spre*(1004.0D0)/(2.45D6*0.622D0)
      gama2 = gama*(ra + rc2)/ra

      !     Real evapotranspiration
      !     -----------------------
      ! LH
      evap = (delta* rn + (1.20D0*1004.0D0/ra)*delta_e)/(delta+gama2) !W/m2
      ! H2O MASS
      evap = evap*(86400.0D0/2.45D6) !mm/day
      evap = amax1(evap,0.0D0)  !Eliminates condensation
   endif
  end function penman

  !=================================================================
  !=================================================================

  function available_energy(temp) result(ae)
    use types, only: r_8
    !implicit none

    real(r_8),intent(in) :: temp
    real(r_8) :: ae

    ae = 2.895 * temp + 52.326D0 !from NCEP-NCAR Reanalysis data
  end function  available_energy

  !=================================================================
  !=================================================================

  function runoff(wa) result(roff)
    use types, only: r_8
    !implicit none

    real(r_8),intent(in) :: wa
    real(r_8):: roff

    !  roff = 38.0D0*((w/wmax)**11.0D0) ! [Eq. 10]
    roff = 11.5D0*((wa)**6.6D0) !from NCEP-NCAR Reanalysis data
  end function  runoff

  !=================================================================
  !=================================================================

  function evpot2 (spre,temp,ur,rn) result(evap)
    use types, only: r_8
    use global_par, only: rcmin, rcmax
    !implicit none

    !Commments from CPTEC-PVM2 code
!    c Entradas
!c --------
!c spre   = pressao aa supeficie (mb)
!c temp   = temperatura (oC)
!c ur     = umidade relativa  (0-1,adimensional)
!c rn     = saldo de radiacao (W m-2)
!c
!c Saida
!c -----
!c evap  = evapotranspiracao potencial sem estresse (mm/dia)

    !     Inputs

    real(r_8),intent(in) :: spre                 !Surface pressure (mb)
    real(r_8),intent(in) :: temp                 !Temperature (oC)
    real(r_8),intent(in) :: ur                   !Relative humidity (0-1,dimensionless)
    real(r_8),intent(in) :: rn                   !Radiation balance (W/m2)
    !     Output
    !     ------
    !
    real(r_8) :: evap                 !Evapotranspiration (mm/day)
    !     Parameters
    !     ----------
    real(r_8) :: ra, t1, t2, es, es1, es2, delta_e, delta
    real(r_8) :: gama, gama2, rc

    ra = rcmin            !s/m

    !     Delta

    t1 = temp + 1.0D0
    t2 = temp - 1.0D0
    es1 = wtt(t1)
    es2 = wtt(t2)
    delta = (es1-es2)/(t1-t2) !mb/oC

    !     Delta_e
    !     -------

    es = wtt (temp)
    delta_e = es*(1.0D0 - ur)    !mb

    !     Stomatal Conductance
    !     --------------------

    rc = rcmin

    !     Gama and gama2
    !     --------------

    gama  = spre*(1004.0D0)/(2.45D6*0.622D0)
    gama2 = gama*(ra + rc)/ra

    !     Potencial evapotranspiration (without stress)
    !     ---------------------------------------------

    evap =(delta*rn + (1.20D0*1004.0D0/ra)*delta_e)/(delta+gama2) !W/m2
    evap = evap*(86400.0D0/2.45D6) !mm/day
    evap = max(evap, 0.0D0)     !Eliminates condensation
  end function evpot2

  !=================================================================
  !=================================================================

  function equilibrium_evap (spre,temp,rn) result(evap)
    ! Equilibrium evapotranspiration (mm/day): radiation term of Penman,
    ! Eeq = Delta/(Delta + gamma) * Rn / lambda (Priestley & Taylor 1972).
    ! Used by the allometric version as the demand of the water stress
    ! modifier, as in Gerten et al. (2004) and Pavlick et al. (2013, Eq. B11).
    ! Same Delta and gamma as penman/evpot2. See note [N6] in budget_allom.f90.
    use types, only: r_8
    real(r_8),intent(in) :: spre   !Surface pressure (mb)
    real(r_8),intent(in) :: temp   !Temperature (oC)
    real(r_8),intent(in) :: rn     !Net radiation (W/m2)
    real(r_8) :: evap              !Equilibrium evapotranspiration (mm/day)
    real(r_8) :: t1, t2, delta, gama

    t1 = temp + 1.0D0
    t2 = temp - 1.0D0
    delta = (wtt(t1) - wtt(t2)) / (t1 - t2)        !mb/oC
    gama  = spre * (1004.0D0) / (2.45D6 * 0.622D0) !mb/oC
    evap = (delta / (delta + gama)) * rn            !W/m2
    evap = evap * (86400.0D0 / 2.45D6)              !mm/day
    evap = max(evap, 0.0D0)
  end function equilibrium_evap

  !=================================================================
  !=================================================================

end module water

! ==============================================================================
! NOTES
! ==============================================================================
!
! [N4] Internal CO2 (ci) in photosynthesis_rate_allom
!
!   In photosynthesis_rate, ci is an empirical function of the air humidity
!   deficit, ci = 0.9 (1 - r/0.1) (ca - Gamma*) + Gamma*, independent of the
!   stomatal conductance. The conductance used for transpiration, however, comes
!   from Medlyn et al. (2011) (canopy_resistence):
!
!       gs = g0 + 1.6 (1 + g1/sqrt(D)) A / ca                                 (1)
!
!   and CO2 diffusion through the stomata requires
!
!       A = gs (ca - ci) / 1.6                                                (2)
!
!   With the empirical ci, (1) and (2) do not hold together (difference of up to
!   0.15 in ci/ca at gridcell 186-239). Solving (1) and (2) with g0 = 0:
!
!       ca - ci = 1.6 A / gs = ca / (1 + g1/sqrt(D))
!       ci / ca = g1 / (g1 + sqrt(D))                (Medlyn et al. 2011, Eq. 13)
!
!   ci does not depend on A, so no iteration is needed: ci is computed first,
!   then A (Farquhar et al. 1980; Collatz et al. 1991 co-limitation, as in
!   photosynthesis_rate), then gs from A with (1). The same ratio is the optimal
!   ci/ca of the least-cost/optimality theory (Prentice et al. 2014).
!
!   Consequences:
!   - g1 sets ci and therefore A and the water-use efficiency; before, it only
!     affected transpiration.
!   - A multiplicative reduction of A (f5) reduces gs in the same proportion
!     (gs is proportional to A), so ci/ca and (2) are kept.
!   - D is the daily mean VPD, limited to 0.001-4 kPa as in canopy_resistence,
!     so that ci and gs use the same D.
!
!   Choices: g0 (0.003 mol m-2 s-1, ~2% of gs) is kept in the conductance for
!   water and left out of ci; it represents the minimum (mostly cuticular)
!   conductance, through which CO2 exchange is negligible (Duursma et al. 2019).
!   C4 photosynthesis is unchanged (mesophyll CO2 from Chen et al. 1994).
!
! References
!   Collatz, G.J., Ball, J.T., Grivet, C. & Berry, J.A. (1991). Physiological and
!     environmental regulation of stomatal conductance, photosynthesis and
!     transpiration. Agricultural and Forest Meteorology, 54, 107-136.
!   Duursma, R.A. et al. (2019). On the minimum leaf conductance: its role in
!     models of plant water use, and ecological and environmental controls.
!     New Phytologist, 221, 693-705.
!   Farquhar, G.D., von Caemmerer, S. & Berry, J.A. (1980). A biochemical model
!     of photosynthetic CO2 assimilation in leaves of C3 species. Planta, 149, 78-90.
!   Medlyn, B.E. et al. (2011). Reconciling the optimal and empirical approaches
!     to modelling stomatal conductance. Global Change Biology, 17, 2134-2144.
!   Prentice, I.C., Dong, N., Gleason, S.M., Maire, V. & Wright, I.J. (2014).
!     Balancing the costs of carbon gain and water transport. Ecology Letters,
!     17, 82-91.
! ==============================================================================
