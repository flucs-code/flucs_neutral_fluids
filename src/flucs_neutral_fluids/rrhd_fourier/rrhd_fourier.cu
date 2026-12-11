/*
 * CUDA kernels for reduced rotating hydrodynamics in Fourier space.
 */

#include "flucs/solvers/fourier/fourier_system.cuh"

////////////////////////////////////////////////////////////////////////////////
// Local Fourier operations
////////////////////////////////////////////////////////////////////////////////

struct Wavevector {
    FLUCS_FLOAT z, x, y;

    __device__ __forceinline__ FLUCS_FLOAT perpendicular_squared() const {
        return x * x + y * y;
    }
};

__device__ __forceinline__ Wavevector get_wavevector(const size_t index) {
    const auto indices = get_indices3d<NZ, NX, HALF_NY>(index);
    return {
        kz_from_ikz(indices.ikz),
        kx_from_ikx(indices.ikx),
        ky_from_iky(indices.iky)
    };
}

extern "C" {

////////////////////////////////////////////////////////////////////////////////
// Core solver functions
////////////////////////////////////////////////////////////////////////////////

// Fetch the left-hand-side linear matrix in [phi, upar] order.
__device__ void get_linear_matrix(
    const size_t index, const FLUCS_FLOAT dt, const double current_time,
    const long long current_step,
    FLUCS_COMPLEX matrix[NUMBER_OF_FIELDS][NUMBER_OF_FIELDS]
) {
    // Wavenumbers
    const Wavevector k = get_wavevector(index);
    const FLUCS_FLOAT kperp_squared = k.perpendicular_squared();

    // Perpendicular viscosity in phi component
    matrix[0][0] = INVERSE_REYNOLDS * kperp_squared;

    if constexpr (NUMBER_OF_FIELDS == 2) {
        // Also add perpendicular viscosity to upar component
        matrix[1][1] = matrix[0][0];

        // Rotation couples phi and upar. The phi equation includes the
        // inverse perpendicular Laplacian. Freeze the kperp = 0 modes.
        const FLUCS_FLOAT rotation = kperp_squared > 0 ? INVERSE_ROSSBY * k.z : 0;

        matrix[0][1] = kperp_squared > 0
            ? FLUCS_COMPLEX(0, rotation / kperp_squared) : FLUCS_COMPLEX(0);
        matrix[1][0] = FLUCS_COMPLEX(0, rotation);
    }
}

// Form u_x = -d_y phi and u_y = d_x phi, and copy upar if present.
__global__ void find_derivatives(
    const FLUCS_COMPLEX fields_global[NUMBER_OF_FIELDS][HALFSIZE],
    FLUCS_COMPLEX derivatives_global[NUMBER_OF_DFT_DERIVATIVES][HALFSIZE]
) {
    const size_t index = blockDim.x * blockIdx.x + threadIdx.x;

    // Check if we are within bounds.
    if (index >= HALFSIZE)
        return;

    // Wavenumbers
    const bool padded = is_mode_padded(index);
    const Wavevector k = get_wavevector(index);

    // Transform phi into velocities
    const FLUCS_COMPLEX phi = padded ? FLUCS_COMPLEX(0) : fields_global[0][index];
    derivatives_global[0][index] = FLUCS_COMPLEX(0, -k.y) * phi;
    derivatives_global[1][index] = FLUCS_COMPLEX(0, k.x) * phi;

    // Copy upar if present
    if constexpr (NUMBER_OF_FIELDS == 2)
        derivatives_global[2][index] = padded
            ? FLUCS_COMPLEX(0) : fields_global[1][index];
}

// Form momentum flux products on the real-space grid.
__global__ void find_nonlinear_bits(
    const FLUCS_FLOAT derivatives_global[NUMBER_OF_DFT_DERIVATIVES][FULLSIZE],
    FLUCS_FLOAT products_global[NUMBER_OF_DFT_BITS][FULLSIZE],
    const bool calculate_cfl, FLUCS_FLOAT* cfl_rate_global
) {
    // Indices
    const size_t index = blockDim.x * blockIdx.x + threadIdx.x;
    const bool in_bounds = index < FULLSIZE;

    // Inactive threads contribute zero but must participate in the
    // block-wide CFL reduction.
    const FLUCS_FLOAT u_x = in_bounds ? derivatives_global[0][index] : 0;
    const FLUCS_FLOAT u_y = in_bounds ? derivatives_global[1][index] : 0;

    // Only the horizontal flow advects the evolved fields.
    if (calculate_cfl) {
        const FLUCS_FLOAT rate = flucs_fabs(u_x) * (NX_UNPADDED / LX)
                               + flucs_fabs(u_y) * (NY_UNPADDED / LY);
        update_cfl(rate, cfl_rate_global);
    }

    if (!in_bounds)
        return;

    // Load all the velocities before storing products into aliased buffers.
    const FLUCS_FLOAT upar = NUMBER_OF_FIELDS == 2
        ? derivatives_global[2][index] : 0;

    products_global[0][index] = u_x * u_x - u_y * u_y;
    products_global[1][index] = u_x * u_y;

    if constexpr (NUMBER_OF_FIELDS == 2) {
        products_global[2][index] = u_x * upar;
        products_global[3][index] = u_y * upar;
    }
}

// Add the nonlinear terms to the explicit rhs
__device__ void add_nonlinear_terms(
    const size_t index, const FLUCS_FLOAT dt, const double current_time,
    const long long current_step,
    const FLUCS_COMPLEX dft_bits_global[NUMBER_OF_DFT_BITS][HALFSIZE],
    FLUCS_COMPLEX explicit_terms[NUMBER_OF_FIELDS]
) {
    const Wavevector k = get_wavevector(index);
    const FLUCS_FLOAT kperp_squared = k.perpendicular_squared();
    if (kperp_squared == 0 || is_mode_padded(index))
        return;

    // Extract nonlinear products
    const FLUCS_COMPLEX ux_ux_minus_uy_uy = dft_bits_global[0][index];
    const FLUCS_COMPLEX ux_uy = dft_bits_global[1][index];

    // Compute the nonlinear terms
    explicit_terms[0] += (DFT_FULLSIZE_FACTOR / kperp_squared)
        * ((k.x * k.x - k.y * k.y) * ux_uy - k.x * k.y * ux_ux_minus_uy_uy);

    // Take the horizontal divergence of the parallel velocity flux.
    if constexpr (NUMBER_OF_FIELDS == 2) {
        const FLUCS_COMPLEX ux_upar = dft_bits_global[2][index];
        const FLUCS_COMPLEX uy_upar = dft_bits_global[3][index];
        
        explicit_terms[1] += FLUCS_COMPLEX(0, DFT_FULLSIZE_FACTOR)
            * (k.x * ux_upar + k.y * uy_upar);
    }
}

// Keep the streamfunction gauge and the mean parallel velocity fixed.
__device__ void complete_timestep_stage(
    const size_t index, const FLUCS_FLOAT dt, const double current_time,
    const long long current_step, FLUCS_COMPLEX fields[NUMBER_OF_FIELDS]
) {
    if (index % (NX * HALF_NY) == 0) {
        fields[0] = 0;
        if constexpr (NUMBER_OF_FIELDS == 2)
            fields[1] = 0;
    }
}

} // extern "C"

////////////////////////////////////////////////////////////////////////////////
// Model helper functions
////////////////////////////////////////////////////////////////////////////////

// Project [phi, upar] onto polarisations with energy |u_plus/minus|^2 / 2.
__device__ __forceinline__
void get_upm_from_fields(
    const FLUCS_FLOAT kperp,
    const FLUCS_COMPLEX fields[NUMBER_OF_FIELDS],
    FLUCS_COMPLEX& u_plus,
    FLUCS_COMPLEX& u_minus
) {
    // Fields at this mode, with zero upar in the one-field system.
    const FLUCS_COMPLEX phi = fields[0];
    const FLUCS_COMPLEX upar = NUMBER_OF_FIELDS == 2
        ? fields[1] : FLUCS_COMPLEX(0);

    // Construct the two polarisations.
    constexpr FLUCS_FLOAT inverse_sqrt_two = 0.7071067811865475244;
    u_plus  = inverse_sqrt_two * (kperp * phi - upar);
    u_minus = inverse_sqrt_two * (kperp * phi + upar);
}

__device__ __forceinline__ FLUCS_FLOAT real_inner_product(
    const FLUCS_COMPLEX a, const FLUCS_COMPLEX b
) {
    return a.real() * b.real() + a.imag() * b.imag();
}

////////////////////////////////////////////////////////////////////////////////
// Forcing
////////////////////////////////////////////////////////////////////////////////

#ifdef FORCING_METHOD_HELICAL_CONTROL
__device__ void add_forcing_explicit(
    const size_t index, const FLUCS_FLOAT current_dt, const double current_time,
    const long long current_step,
    const FLUCS_COMPLEX fields_forcing[NUMBER_OF_FIELDS],
    FLUCS_COMPLEX explicit_terms[NUMBER_OF_FIELDS]
) {
    // Only force modes within the specified range.
    if (!forcing_range_mask(index))
        return;

    // Wavenumbers
    const Wavevector k = get_wavevector(index);
    const FLUCS_FLOAT kperp = flucs_sqrt(k.perpendicular_squared());

    // Decompose into helicity branches
    FLUCS_COMPLEX u_plus, u_minus;
    get_upm_from_fields(kperp, fields_forcing, u_plus, u_minus);

    // Set floor on forced modes
    const FLUCS_FLOAT plus_squared = real_inner_product(u_plus, u_plus);
    const FLUCS_FLOAT minus_squared = real_inner_product(u_minus, u_minus);

    const FLUCS_FLOAT minimum_squared = (FLUCS_FLOAT)1e-30;
    if ((FORCING_EPSILON_PLUS > 0 && plus_squared < minimum_squared)
        || (FORCING_EPSILON_MINUS > 0 && minus_squared < minimum_squared))
        return;

    // Define forcing rates
    const FLUCS_FLOAT plus_rate = FORCING_EPSILON_PLUS > 0
        ? FORCING_EPSILON_PLUS / plus_squared : 0;
    const FLUCS_FLOAT minus_rate = FORCING_EPSILON_MINUS > 0
        ? FORCING_EPSILON_MINUS / minus_squared : 0;

    // Add a limiter to prevent forcing overshooting
    const FLUCS_FLOAT max_rate = plus_rate > minus_rate ? plus_rate : minus_rate;
    const FLUCS_FLOAT ratio = current_dt * max_rate / ((FLUCS_FLOAT)0.2);
    const FLUCS_FLOAT limiter = FLOAT_ONE / (FLOAT_ONE + ratio * ratio);
    
    const FLUCS_COMPLEX force_plus = (limiter * plus_rate) * u_plus;
    const FLUCS_COMPLEX force_minus = (limiter * minus_rate) * u_minus;

    // Transform back to the usual fields and construct forcing
    constexpr FLUCS_FLOAT inverse_sqrt_two = 0.7071067811865475244;

    explicit_terms[0] -= (inverse_sqrt_two / kperp) * (force_plus + force_minus);
    if constexpr (NUMBER_OF_FIELDS == 2)
        explicit_terms[1] -= inverse_sqrt_two * (force_minus - force_plus);
}
#endif // FORCING_METHOD_HELICAL_CONTROL

#ifdef FORCING_METHOD_BENAVIDES
extern "C" {
__device__ FLUCS_COMPLEX benavides_forcing_global[HALFSIZE];
}

__device__ void add_forcing_explicit(
    const size_t index, const FLUCS_FLOAT current_dt, const double current_time,
    const long long current_step,
    const FLUCS_COMPLEX fields_forcing[NUMBER_OF_FIELDS],
    FLUCS_COMPLEX explicit_terms[NUMBER_OF_FIELDS]
) {
    // The force is fixed in time and zero outside the forced annulus.
    explicit_terms[0] -= benavides_forcing_global[index];
}
#endif // FORCING_METHOD_BENAVIDES

////////////////////////////////////////////////////////////////////////////////
// Diagnostics
////////////////////////////////////////////////////////////////////////////////

enum Invariant { Energy, EnergyPhi, EnergyUpar, Helicity, Enstrophy };

// Compute the contribution of one mode to the selected invariant.
template<Invariant invariant>
struct Invariant_Functor {
    const FLUCS_COMPLEX (* __restrict__ fields_global)[HALFSIZE];

    __device__ __forceinline__ FLUCS_FLOAT operator()(const size_t index) const {

        // Wavenumbers
        const Wavevector k = get_wavevector(index);
        const FLUCS_FLOAT kperp_squared = k.perpendicular_squared();

        // Fields
        const FLUCS_COMPLEX phi = fields_global[0][index];
        const FLUCS_COMPLEX upar = NUMBER_OF_FIELDS == 2
            ? fields_global[1][index] : FLUCS_COMPLEX(0);

        // Helicity and enstrophy
        if constexpr (invariant == Helicity)
            return -2 * kperp_squared * real_inner_product(upar, phi);
        if constexpr (invariant == Enstrophy)
            return (FLUCS_FLOAT)0.5 * kperp_squared * kperp_squared
                * real_inner_product(phi, phi);

        // Contributions to the energy from phi and upar
        const FLUCS_FLOAT Wphi = (FLUCS_FLOAT)0.5 * kperp_squared
            * real_inner_product(phi, phi);
        const FLUCS_FLOAT Wupar = (FLUCS_FLOAT)0.5 * real_inner_product(upar, upar);

        // Return the requested contribution
        if constexpr (invariant == EnergyPhi)
            return Wphi;
        if constexpr (invariant == EnergyUpar)
            return Wupar;

        return Wphi + Wupar;
    }
};

// Compute the transfer from upar to phi due to linear rotation.
struct EnergyExchange_Functor {
    const FLUCS_COMPLEX (* __restrict__ fields_global)[HALFSIZE];

    __device__ __forceinline__ FLUCS_FLOAT operator()(const size_t index) const {
        if constexpr (NUMBER_OF_FIELDS == 2) {

            // Wavenumbers
            const Wavevector k = get_wavevector(index);

            // Parallel derivative of phi
            const FLUCS_COMPLEX dphi_dz = FLUCS_COMPLEX(0, k.z)
                * fields_global[0][index];

            // Exchange term
            return INVERSE_ROSSBY * real_inner_product(
                fields_global[1][index], dphi_dz
            );
        }
        return 0;
    }
};

// The linear source of perpendicular enstrophy is kperp^2 times the
// transfer into phi, since enstrophy carries one more factor of kperp^2.
struct EnstrophyLinearRate_Functor {
    const FLUCS_COMPLEX (* __restrict__ fields_global)[HALFSIZE];

    __device__ __forceinline__ FLUCS_FLOAT operator()(const size_t index) const {

        // Wavevector
        const Wavevector k = get_wavevector(index);

        // Exchange term
        return k.perpendicular_squared() * EnergyExchange_Functor{fields_global}(index);
    }
};

// Compute the signed viscous rate of a quadratic invariant.
template<Invariant invariant>
struct Viscosity_Functor {
    const FLUCS_COMPLEX (* __restrict__ fields_global)[HALFSIZE];

    __device__ __forceinline__ FLUCS_FLOAT operator()(const size_t index) const {
        const Wavevector k = get_wavevector(index);
        return -2 * (FLUCS_FLOAT)INVERSE_REYNOLDS * k.perpendicular_squared()
            * Invariant_Functor<invariant>{fields_global}(index);
    }
};

// Compute the signed hyperdissipation rate for one enabled component.
template<Invariant invariant>
struct HyperdissipationRate_Functor {
    const FLUCS_COMPLEX (* __restrict__ fields_global)[HALFSIZE];
    const FLUCS_FLOAT adaptive_rate;
    const int component;

    __device__ __forceinline__ FLUCS_FLOAT operator()(const size_t index) const {
        return -2 * HyperdissipationSelector_Functor<Invariant_Functor<invariant>>{
            {fields_global}, adaptive_rate, component
        }(index);
    }
};

// Compute the rate due to either advection or explicit forcing.
template<Invariant invariant, bool nonlinear>
struct ExplicitRate_Functor {
    const FLUCS_COMPLEX (* __restrict__ fields_global)[HALFSIZE];
    const FLUCS_COMPLEX (* __restrict__ dft_bits_global)[HALFSIZE];
    const FLUCS_FLOAT dt;
    const double time;
    const long long step;

    __device__ __forceinline__ FLUCS_FLOAT operator()(const size_t index) const {

        // Wavenumbers
        const Wavevector k = get_wavevector(index);
        const FLUCS_FLOAT kperp_squared = k.perpendicular_squared();

        // Check padding
        if (kperp_squared == 0 || is_mode_padded(index))
            return 0;

        // Use the same left-hand-side terms as the timestepper.
        FLUCS_COMPLEX terms[NUMBER_OF_FIELDS] = {};
        if constexpr (nonlinear) {
#ifdef NONLINEAR
            add_nonlinear_terms(index, dt, time, step, dft_bits_global, terms);
#endif
        } else {
#ifdef FORCING_EXPLICIT
            FLUCS_COMPLEX forcing_fields[NUMBER_OF_FIELDS];
            get_forcing_fields(index, fields_global, forcing_fields);
            add_forcing_explicit(index, dt, time, step, forcing_fields, terms);
#endif
        }

        // Get fields
        const FLUCS_COMPLEX phi = fields_global[0][index];
        const FLUCS_COMPLEX upar = NUMBER_OF_FIELDS == 2
            ? fields_global[1][index] : FLUCS_COMPLEX(0);

        // Compute the rate of change of the invariant
        const FLUCS_COMPLEX upar_term = NUMBER_OF_FIELDS == 2
            ? terms[1] : FLUCS_COMPLEX(0);
        const FLUCS_FLOAT phi_rate = -kperp_squared
            * real_inner_product(phi, terms[0]);

        // Return the requested contribution
        if constexpr (invariant == Energy)
            return phi_rate - real_inner_product(upar, upar_term);
        if constexpr (invariant == Helicity)
            return 2 * kperp_squared * (
                real_inner_product(phi, upar_term)
                + real_inner_product(upar, terms[0])
            );
        return kperp_squared * phi_rate;
    }
};
