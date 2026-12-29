/*!
 * \file CFluidModel_tests.cpp
 * \brief AD unit tests for the fluid model classes.
 * \author E.Bunschoten
 * \version 8.6.0 "Harrier"
 *
 * SU2 Project Website: https://su2code.github.io
 *
 * The SU2 Project is maintained by the SU2 Foundation
 * (http://su2foundation.org)
 *
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 *
 * SU2 is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * SU2 is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with SU2. If not, see <http://www.gnu.org/licenses/>.
 */

#include "catch.hpp"
#include <sstream>
#include "../../../SU2_CFD/include/fluid/CFluidModel.hpp"
#include "../../../SU2_CFD/include/fluid/CIdealGas.hpp"
#include "../../../SU2_CFD/include/fluid/CDataDrivenFluid.hpp"
#include "../../../SU2_CFD/include/fluid/CPengRobinson.hpp"

/*!
 * \brief Compare the AD gradient of a fluid property with central finite differences.
 * \param[in] x, y - Inputs of the state function.
 * \param[in] set_start - Sets the state from which iterative solvers start.
 * \param[in] set_state - Calls the state function for the inputs.
 * \param[in] get_property - Returns the fluid property.
 */
template <class SetStart, class SetState, class GetProperty>
void CheckGradient(su2double x, su2double y, const SetStart& set_start, const SetState& set_state,
                   const GetProperty& get_property) {
  const auto evaluate = [&](su2double val_x, su2double val_y) {
    set_start();
    set_state(val_x, val_y);
    return SU2_TYPE::GetValue(get_property());
  };
  const passivedouble step = 1e-5;
  const passivedouble gradient_x = (evaluate(x * (1 + step), y) - evaluate(x * (1 - step), y)) / (2 * step);
  const passivedouble gradient_y = (evaluate(x, y * (1 + step)) - evaluate(x, y * (1 - step))) / (2 * step);

  AD::Reset();
  set_start();
  AD::StartRecording();
  AD::RegisterInput(x);
  AD::RegisterInput(y);

  set_state(x, y);
  su2double property = get_property();

  AD::RegisterOutput(property);
  AD::StopRecording();

  SU2_TYPE::SetDerivative(property, 1.0);
  AD::ComputeAdjoint();

  /*--- Compare relative changes, some of the gradients are 0. ---*/
  const passivedouble scale = SU2_TYPE::GetValue(property);
  CHECK(SU2_TYPE::GetDerivative(x) * SU2_TYPE::GetValue(x) / scale == Approx(gradient_x / scale).margin(1e-5));
  CHECK(SU2_TYPE::GetDerivative(y) * SU2_TYPE::GetValue(y) / scale == Approx(gradient_y / scale).margin(1e-5));

  AD::ClearAdjoints();
  AD::Reset();
}

void FluidModelADChecks(CFluidModel* fluid_model, su2double val_p, su2double val_T) {
  /*--- Consistency tests for the fluid model secondary variables and AD integration. ---*/

  /*--- Extract fluid density and static energy. ---*/
  fluid_model->SetTDState_PT(val_p, val_T);
  su2double val_rho = fluid_model->GetDensity();
  su2double val_e = fluid_model->GetStaticEnergy();

  /*--- Test 1: check consistency of pressure derivatives. ---*/
  AD::Reset();
  AD::StartRecording();
  AD::RegisterInput(val_rho);
  AD::RegisterInput(val_e);

  fluid_model->SetTDState_rhoe(val_rho, val_e);
  su2double val_p_pred = fluid_model->GetPressure();
  AD::RegisterOutput(val_p_pred);
  AD::StopRecording();

  SU2_TYPE::SetDerivative(val_p_pred, 1.0);
  AD::ComputeAdjoint();

  /*--- Extract pressure derivatives from fluid model and AD. ---*/
  const su2double dpdrho_e_AD = SU2_TYPE::GetDerivative(val_rho);
  const su2double dpde_rho_AD = SU2_TYPE::GetDerivative(val_e);
  const su2double dpdrho_e_pred = fluid_model->GetdPdrho_e();
  const su2double dpde_rho_pred = fluid_model->GetdPde_rho();

  CHECK(SU2_TYPE::GetValue(dpdrho_e_AD) == Approx(SU2_TYPE::GetValue(dpdrho_e_pred)));
  CHECK(SU2_TYPE::GetValue(dpde_rho_AD) == Approx(SU2_TYPE::GetValue(dpde_rho_pred)));

  /*--- Test 2: check consistency of temperature derivatives. ---*/
  AD::Reset();
  AD::StartRecording();
  AD::RegisterInput(val_rho);
  AD::RegisterInput(val_e);

  fluid_model->SetTDState_rhoe(val_rho, val_e);
  su2double val_T_pred = fluid_model->GetTemperature();

  AD::RegisterOutput(val_T_pred);
  AD::StopRecording();

  SU2_TYPE::SetDerivative(val_T_pred, 1.0);
  AD::ComputeAdjoint();

  /*--- Extract temperature derivatives from fluid model and AD. ---*/
  const su2double dTdrho_e_AD = SU2_TYPE::GetDerivative(val_rho);
  const su2double dTde_rho_AD = SU2_TYPE::GetDerivative(val_e);
  const su2double dTdrho_e_pred = fluid_model->GetdTdrho_e();
  const su2double dTde_rho_pred = fluid_model->GetdTde_rho();

  CHECK(SU2_TYPE::GetValue(dTdrho_e_AD) == Approx(SU2_TYPE::GetValue(dTdrho_e_pred)));
  CHECK(SU2_TYPE::GetValue(dTde_rho_AD) == Approx(SU2_TYPE::GetValue(dTde_rho_pred)));

  /*--- Test 3: check consistency of specific heat at constant pressure. ---*/
  const su2double drhode_p = -dpde_rho_AD / dpdrho_e_AD;
  const su2double dTde_p = dTde_rho_AD + dTdrho_e_AD * drhode_p;
  const su2double dhde_rho = 1 + dpde_rho_AD / val_rho;
  const su2double dhdrho_e = -val_p * (1 / pow(val_rho, 2)) + dpdrho_e_AD / val_rho;
  const su2double dhde_p = dhde_rho + drhode_p * dhdrho_e;
  const su2double Cp_AD = dhde_p / dTde_p;
  const su2double Cp_pred = fluid_model->GetCp();

  CHECK(SU2_TYPE::GetValue(Cp_AD) == Approx(SU2_TYPE::GetValue(Cp_pred)));

  /*--- Test 4: check consistency of secondary variables for non-reflecting boundary conditions.---*/
  AD::Reset();
  AD::StartRecording();
  AD::RegisterInput(val_p);
  AD::RegisterInput(val_rho);

  fluid_model->ComputeDerivativeNRBC_Prho(val_p, val_rho);
  su2double val_s_pred = fluid_model->GetEntropy();

  AD::RegisterOutput(val_s_pred);
  AD::StopRecording();

  SU2_TYPE::SetDerivative(val_s_pred, 1.0);
  AD::ComputeAdjoint();
  const su2double dsdp_rho_AD = SU2_TYPE::GetDerivative(val_p);
  const su2double dsdrho_p_AD = SU2_TYPE::GetDerivative(val_rho);
  const su2double dsdp_rho_pred = fluid_model->GetdsdP_rho();
  const su2double dsdrho_p_pred = fluid_model->Getdsdrho_P();

  CHECK(SU2_TYPE::GetValue(dsdp_rho_pred) == Approx(SU2_TYPE::GetValue(dsdp_rho_AD)));
  CHECK(SU2_TYPE::GetValue(dsdrho_p_pred) == Approx(SU2_TYPE::GetValue(dsdrho_p_AD)));

  /*--- Test 5: check the gradients of the state computed from enthalpy and entropy. ---*/
  AD::Reset();
  fluid_model->SetTDState_PT(val_p, val_T);
  const su2double val_h = fluid_model->GetStaticEnergy() + fluid_model->GetPressure() / fluid_model->GetDensity();
  const su2double val_s = fluid_model->GetEntropy();

  const auto set_start = [&]() { fluid_model->SetTDState_PT(0.98 * val_p, 0.99 * val_T); };
  const auto set_hs = [&](su2double h, su2double s) { fluid_model->SetTDState_hs(h, s); };
  CheckGradient(val_h, val_s, set_start, set_hs, [&]() { return fluid_model->GetTemperature(); });
  CheckGradient(val_h, val_s, set_start, set_hs, [&]() { return fluid_model->GetPressure(); });

  /*--- Test 6: check the gradients of the secondary variables for non-reflecting boundary conditions. ---*/
  const auto set_prho = [&](su2double p, su2double rho) { fluid_model->ComputeDerivativeNRBC_Prho(p, rho); };
  CheckGradient(val_p, val_rho, set_start, set_prho, [&]() { return fluid_model->Getdhdrho_P(); });
  CheckGradient(val_p, val_rho, set_start, set_prho, [&]() { return fluid_model->GetdhdP_rho(); });
  CheckGradient(val_p, val_rho, set_start, set_prho, [&]() { return fluid_model->Getdsdrho_P(); });
  CheckGradient(val_p, val_rho, set_start, set_prho, [&]() { return fluid_model->GetdsdP_rho(); });
}

TEST_CASE("AD test case for ideal gas fluid model", "[AD tests]") {
  CIdealGas* fluid_model = new CIdealGas(1.4, 287.0, true);
  FluidModelADChecks(fluid_model, 101325, 300.0);

  delete fluid_model;
}

TEST_CASE("AD test case for data-driven fluid model", "[AD tests]") {
  std::stringstream config_options;

  config_options << "SOLVER=RANS" << std::endl;
  config_options << "KIND_TURB_MODEL=SA" << std::endl;
  config_options << "SA_OPTIONS= NONE" << std::endl;
  config_options << "REYNOLDS_NUMBER=1e6" << std::endl;
  config_options << "FLUID_MODEL=DATADRIVEN_FLUID" << std::endl;
  config_options << "USE_PINN=YES" << std::endl;
  config_options << "INTERPOLATION_METHOD=MLP" << std::endl;
  config_options << "FILENAMES_INTERPOLATOR=(src/SU2/UnitTests/SU2_CFD/fluid/MLP_PINN.mlp)" << std::endl;
  config_options << "CONV_NUM_METHOD_FLOW=JST" << std::endl;

  /*--- Setup ---*/

  CConfig* config = new CConfig(config_options, SU2_COMPONENT::SU2_CFD, false);

  /*--- Define fluid model ---*/
  CDataDrivenFluid* fluid_model = new CDataDrivenFluid(config, false);

  FluidModelADChecks(fluid_model, 3e5, 520.0);
  FluidModelADChecks(fluid_model, 1.83e6, 523.0);

  delete config;
  delete fluid_model;
}
