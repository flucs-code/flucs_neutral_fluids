/*
 * Contains all the CUDA code for the incompressible Navier-Stokes equations in Fourier space.
 */

// A lot of basic functionality is already implemented here
#include "flucs/solvers/fourier/fourier_system.cuh"

////////////////////////////////////////////////////////////////////////////////
// Local Fourier vector operations
////////////////////////////////////////////////////////////////////////////////

struct Wavevector {
    FLUCS_FLOAT z, x, y;

    // Mod-square of a wavevector
    __device__ __forceinline__ FLUCS_FLOAT squared_norm() const {
        return z * z + x * x + y * y;
    }
};

__device__ __forceinline__ Wavevector get_wavevector(const size_t index) {
    // Indices
    const auto indices = get_indices3d<NZ, NX, HALF_NY>(index);

    // Wavenumbers
    FLUCS_FLOAT kz = kz_from_ikz(indices.ikz);
    FLUCS_FLOAT kx = kx_from_ikx(indices.ikx);
    FLUCS_FLOAT ky = ky_from_iky(indices.iky);

    return {kz, kx, ky};
}

template<typename A, typename B, typename C>
__device__ __forceinline__ void cross_product(
    const A (&a)[3], 
    const B (&b)[3], 
     C (&result)[3]
) {
    // Compute the cross product of two vectors
    result[0] = a[1] * b[2] - a[2] * b[1];
    result[1] = a[2] * b[0] - a[0] * b[2];
    result[2] = a[0] * b[1] - a[1] * b[0];
}

template<typename T>
__device__ __forceinline__ void project_vector(
    const Wavevector k, 
    const FLUCS_FLOAT k2, 
    T* vector
) {
    // Assume that this is the identity for the zero mode
    if (k2 == 0)
        return;

    // Parallel contribution of vector along wavevector k
    const T parallel = (k.z * vector[0] + k.x * vector[1] + k.y * vector[2]) / k2;

    // Project out the parallel component
    vector[0] -= k.z * parallel;
    vector[1] -= k.x * parallel;
    vector[2] -= k.y * parallel;
}

__device__ __forceinline__ void fourier_curl(
    const Wavevector k, 
    const FLUCS_COMPLEX (&vector)[3],
    FLUCS_COMPLEX (&curl)[3]
) {
    // Initialise derivative array i * k (real, imaginary) for each component
    const FLUCS_COMPLEX derivatives[3] = {{0, k.z}, {0, k.x}, {0, k.y}};

    // Perform curl using cross product
    cross_product(derivatives, vector, curl);
}

__device__ __forceinline__ void load_vector(
    const size_t index, 
    const FLUCS_COMPLEX fields_global[NUMBER_OF_FIELDS][HALFSIZE],
    FLUCS_COMPLEX (&velocity)[3]
) {
    // Loads a vector from global memory into a local array
    #pragma unroll
    for (int component = 0; component < 3; ++component)
        velocity[component] = fields_global[component][index];
}

__device__ __forceinline__ FLUCS_FLOAT real_inner_product(
    const FLUCS_COMPLEX (&a)[3], const FLUCS_COMPLEX (&b)[3]
) {
    // Take the real part of the dot product of conjugate(a) with b.
    FLUCS_FLOAT result = 0;
    #pragma unroll
    for (int component = 0; component < 3; ++component)
        result += a[component].real() * b[component].real()
                + a[component].imag() * b[component].imag();
    return result;
}

extern "C" {

////////////////////////////////////////////////////////////////////////////////
// Core solver functions
////////////////////////////////////////////////////////////////////////////////

// Project each Fourier vector in place.
__global__ void project_vector_field(
    FLUCS_COMPLEX fields_global[NUMBER_OF_FIELDS][HALFSIZE]
) {
    const size_t index = blockDim.x * blockIdx.x + threadIdx.x;

    // Check if we are within bounds
    if (index >= HALFSIZE)
        return;

    // Wavenumber and vector components
    const Wavevector k = get_wavevector(index);
    FLUCS_COMPLEX vector[3];
    load_vector(index, fields_global, vector);

    // Project
    project_vector(k, k.squared_norm(), vector);

    // Write projected vector to the original array
    #pragma unroll
    for (int component = 0; component < 3; ++component)
        fields_global[component][index] = vector[component];
}

// Fetches the linear matrix for a given fourier mode
__device__ void get_linear_matrix(
    const size_t index, 
    const FLUCS_FLOAT dt, 
    const double current_time,
    const long long current_step,
    FLUCS_COMPLEX matrix[NUMBER_OF_FIELDS][NUMBER_OF_FIELDS]
) {
    // Wavenumber and magnitude
    const Wavevector k = get_wavevector(index);
    const FLUCS_FLOAT k2 = k.squared_norm();

    // Rotation vector divided by the Rossby number
    const FLUCS_FLOAT coriolis[3] = {
        (FLUCS_FLOAT)INVERSE_ROSSBY_Z,
        (FLUCS_FLOAT)INVERSE_ROSSBY_X,
        (FLUCS_FLOAT)INVERSE_ROSSBY_Y
    };

    // Construct matrix 
    #pragma unroll
    for (int column = 0; column < NUMBER_OF_FIELDS; ++column) {
        // Select velocity component
        FLUCS_FLOAT basis[3] = {};
        FLUCS_FLOAT rotation[3];
        basis[column] = 1;

        // Project velocity before computing the Coriolis acceleration
        project_vector(k, k2, basis);
        cross_product(coriolis, basis, rotation);

        // Project acceleration term
        project_vector(k, k2, rotation);

        // Store result
        #pragma unroll
        for (int row = 0; row < NUMBER_OF_FIELDS; ++row)
            matrix[row][column] = rotation[row];

        // Add viscosity (diagonal)
        matrix[column][column] += INVERSE_REYNOLDS * k2;
    }
}

// Finds the derivatives (in Fourier space) required to construct the nonlinear
// terms entering through the vorticity cross product
__global__ void find_derivatives(
    const FLUCS_COMPLEX fields_global[NUMBER_OF_FIELDS][HALFSIZE],
    FLUCS_COMPLEX derivatives_global[NUMBER_OF_DFT_DERIVATIVES][HALFSIZE]
) {
    const size_t index = blockDim.x * blockIdx.x + threadIdx.x;

    // Check if we are within bounds
    if (index >= HALFSIZE)
        return;

    // Check if mode should be zeroed
    if (is_mode_padded(index)) {
        derivatives_global[0][index] = 0;
        derivatives_global[1][index] = 0;
        derivatives_global[2][index] = 0;
        derivatives_global[3][index] = 0;
        derivatives_global[4][index] = 0;
        derivatives_global[5][index] = 0;
        return;
    }

    // Load velocity and compute vorticity
    const Wavevector k = get_wavevector(index);
    FLUCS_COMPLEX velocity[3];
    FLUCS_COMPLEX vorticity[3];
    load_vector(index, fields_global, velocity);
    fourier_curl(k, velocity, vorticity);

    // These arrays may alias, so load every remaining input before writing
    // any nonlinear product.
    derivatives_global[0][index] = velocity[0];
    derivatives_global[1][index] = velocity[1];
    derivatives_global[2][index] = velocity[2];
    derivatives_global[3][index] = vorticity[0];
    derivatives_global[4][index] = vorticity[1];
    derivatives_global[5][index] = vorticity[2];
}

// Finds the nonlinear combinations of (real-space) derivatives required to
// construct the nonlinear terms
__global__ void find_nonlinear_bits(
    const FLUCS_FLOAT derivatives_global[NUMBER_OF_DFT_DERIVATIVES][FULLSIZE],
    FLUCS_FLOAT products_global[NUMBER_OF_DFT_BITS][FULLSIZE],
    const bool calculate_cfl, FLUCS_FLOAT* cfl_rate_global
) {
    const size_t index = blockDim.x * blockIdx.x + threadIdx.x;
    const bool in_bounds = index < FULLSIZE;

    // Inactive threads contribute zero but must participate in the
    // block-wide CFL reduction.
    const FLUCS_FLOAT u_z = in_bounds
        ? derivatives_global[0][index]
        : (FLUCS_FLOAT)0;

    const FLUCS_FLOAT u_x = in_bounds
        ? derivatives_global[1][index]
        : (FLUCS_FLOAT)0;

    const FLUCS_FLOAT u_y = in_bounds
        ? derivatives_global[2][index]
        : (FLUCS_FLOAT)0;

    // Compute the advective CFL rate
    if (calculate_cfl) {
        const FLUCS_FLOAT rate = flucs_fabs(u_z) * (NZ_UNPADDED / LZ)
                               + flucs_fabs(u_x) * (NX_UNPADDED / LX)
                               + flucs_fabs(u_y) * (NY_UNPADDED / LY);
        update_cfl(rate, cfl_rate_global);
    }

    if (!in_bounds)
        return;

    // Derivatives and products can alias. Load all inputs before storing.
    const FLUCS_FLOAT omega_z = derivatives_global[3][index];
    const FLUCS_FLOAT omega_x = derivatives_global[4][index];
    const FLUCS_FLOAT omega_y = derivatives_global[5][index];

    // Form u x omega before the forward Fourier transform
    const FLUCS_FLOAT velocity[3] = {u_z, u_x, u_y};
    const FLUCS_FLOAT vorticity[3] = {omega_z, omega_x, omega_y};
    FLUCS_FLOAT product[3];
    cross_product(velocity, vorticity, product);

    // Store products
    products_global[0][index] = product[0];
    products_global[1][index] = product[1];
    products_global[2][index] = product[2];
}

// Add the projected nonlinear product to the explicit terms.
__device__ void add_nonlinear_terms(
    const size_t index, const FLUCS_FLOAT dt, const double current_time,
    const long long current_step,
    const FLUCS_COMPLEX dft_bits_global[NUMBER_OF_DFT_BITS][HALFSIZE],
    FLUCS_COMPLEX explicit_terms[NUMBER_OF_FIELDS]
) {
    // Evolve only solved modes and keep the mean velocity fixed at zero.
    if (index == 0 || is_mode_padded(index))
        return;

    // Load fourier components of u x omega
    const Wavevector k = get_wavevector(index);
    FLUCS_COMPLEX product[3];
    load_vector(index, dft_bits_global, product);

    // Project
    project_vector(k, k.squared_norm(), product);

    // Calculate nonlinear terms
    #pragma unroll
    for (int component = 0; component < NUMBER_OF_FIELDS; ++component)
        explicit_terms[component] -= DFT_FULLSIZE_FACTOR * product[component];
}

// Reapply the velocity constraints after each timestep stage.
__device__ void complete_timestep_stage(
    const size_t index, const FLUCS_FLOAT dt, const double current_time,
    const long long current_step, FLUCS_COMPLEX fields[NUMBER_OF_FIELDS]
) {
    // Set the mean velocity to zero.
    if (index == 0) {
        #pragma unroll
        for (int component = 0; component < NUMBER_OF_FIELDS; ++component)
            fields[component] = 0;
        return;
    }

    // Project the stage velocity, including the forcing contribution.
    const Wavevector k = get_wavevector(index);
    project_vector(k, k.squared_norm(), fields);
}

} // extern "C"

////////////////////////////////////////////////////////////////////////////////
// Forcing
////////////////////////////////////////////////////////////////////////////////

#ifdef FORCING_METHOD_HELICAL_CONTROL
__device__ void add_forcing_explicit(
    const size_t index,
    const FLUCS_FLOAT current_dt,
    const double current_time,
    const long long current_step,
    const FLUCS_COMPLEX fields_forcing[NUMBER_OF_FIELDS],
    FLUCS_COMPLEX explicit_terms[NUMBER_OF_FIELDS]
) {
    // Return if the mode is outside the forcing range.
    if (!forcing_range_mask(index))
        return;

    // Wavenumbers
    const Wavevector k = get_wavevector(index);
    const FLUCS_FLOAT k2 = k.squared_norm();
    const FLUCS_FLOAT kmod = flucs_sqrt(k2);

    // Divergence-free velocity and corresponding vorticity
    FLUCS_COMPLEX velocity[3] = {
        fields_forcing[0], fields_forcing[1], fields_forcing[2]
    };
    project_vector(k, k2, velocity);

    FLUCS_COMPLEX vorticity[3];
    fourier_curl(k, velocity, vorticity);

    // Split into curl eigenstates u_+ and u_- = (u +/- omega / |k|) / 2.
    FLUCS_COMPLEX u_plus[3], u_minus[3];
    #pragma unroll
    for (int component = 0; component < 3; ++component) {
        const FLUCS_COMPLEX scaled_vorticity = vorticity[component] / kmod;
        u_plus[component]  = (FLUCS_FLOAT)0.5 * (velocity[component] + scaled_vorticity);
        u_minus[component] = (FLUCS_FLOAT)0.5 * (velocity[component] - scaled_vorticity);
    }

    // Skip modes with negligible amplitude.
    const FLUCS_FLOAT plus_squared = real_inner_product(u_plus, u_plus);
    const FLUCS_FLOAT minus_squared = real_inner_product(u_minus, u_minus);
    const FLUCS_FLOAT minimum_squared = (FLUCS_FLOAT)1e-30;
    if ((FORCING_EPSILON_PLUS > 0 && plus_squared < minimum_squared)
        || (FORCING_EPSILON_MINUS > 0 && minus_squared < minimum_squared))
        return;

    // A gain of P / |u|^2 supplies power P to that eigenstate.
    const FLUCS_FLOAT plus_rate = FORCING_EPSILON_PLUS > 0
        ? FORCING_EPSILON_PLUS / plus_squared : 0;
    const FLUCS_FLOAT minus_rate = FORCING_EPSILON_MINUS > 0
        ? FORCING_EPSILON_MINUS / minus_squared : 0;

    // Limit both rates equally to preserve the modal injection imbalance.
    const FLUCS_FLOAT max_rate = plus_rate > minus_rate ? plus_rate : minus_rate;
    const FLUCS_FLOAT ratio = current_dt * max_rate / ((FLUCS_FLOAT)0.2);
    const FLUCS_FLOAT limiter = FLOAT_ONE / (FLOAT_ONE + ratio * ratio);
    const FLUCS_FLOAT limited_plus_rate = limiter * plus_rate;
    const FLUCS_FLOAT limited_minus_rate = limiter * minus_rate;

    // The explicit terms are stored on the left-hand side.
    #pragma unroll
    for (int component = 0; component < 3; ++component) {
        explicit_terms[component] -= limited_plus_rate * u_plus[component]
                                   + limited_minus_rate * u_minus[component];
    }
}
#endif // FORCING_METHOD_HELICAL_CONTROL

////////////////////////////////////////////////////////////////////////////////
// Scalar diagnostic contributions
////////////////////////////////////////////////////////////////////////////////

enum Invariant { Energy, Helicity, Enstrophy };

// Compute the modal energy, helicity or enstrophy.
template<Invariant invariant>
struct Invariant_Functor {
    const FLUCS_COMPLEX (* __restrict__ fields_global)[HALFSIZE];

    __device__ __forceinline__ FLUCS_FLOAT operator()(const size_t index) const {
        // Load the velocity. Energy is half its squared magnitude.
        FLUCS_COMPLEX velocity[3];
        load_vector(index, fields_global, velocity);

        if constexpr (invariant == Energy) {
            return (FLUCS_FLOAT)0.5 * real_inner_product(velocity, velocity);
        } else {
            // Helicity and enstrophy also need the curl of velocity.
            FLUCS_COMPLEX vorticity[3];
            fourier_curl(get_wavevector(index), velocity, vorticity);

            // Helicity is the real velocity-vorticity inner product.
            if constexpr (invariant == Helicity)
                return real_inner_product(velocity, vorticity);

            // Enstrophy is half the squared magnitude of vorticity.
            return (FLUCS_FLOAT)0.5 * real_inner_product(vorticity, vorticity);
        }
    }
};

// Compute the signed viscous rate of a quadratic invariant.
template<Invariant invariant>
struct Viscosity_Functor {
    const FLUCS_COMPLEX (* __restrict__ fields_global)[HALFSIZE];

    __device__ __forceinline__ FLUCS_FLOAT operator()(const size_t index) const {
        // Viscosity damps each factor at the rate |k|^2 / Re.
        return -2 * (FLUCS_FLOAT)INVERSE_REYNOLDS
                 * get_wavevector(index).squared_norm()
                 * Invariant_Functor<invariant>{fields_global}(index);
    }
};

// Compute the signed rate from one enabled hyperdissipation component.
template<Invariant invariant>
struct HyperdissipationRate_Functor {
    const FLUCS_COMPLEX (* __restrict__ fields_global)[HALFSIZE];
    const FLUCS_FLOAT adaptive_rate;
    const int component;

    __device__ __forceinline__ FLUCS_FLOAT operator()(const size_t index) const {
        // Both factors are damped by the selected component.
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
        // The mean and padded modes do not contribute to the budget.
        if (index == 0 || is_mode_padded(index))
            return 0;

        // Use the same left-hand-side contributions as the timestepper.
        FLUCS_COMPLEX terms[3] = {};
        if constexpr (nonlinear) {
#ifdef NONLINEAR
            add_nonlinear_terms(index, dt, time, step, dft_bits_global, terms);
#endif
        } else {
#ifdef FORCING_EXPLICIT
            FLUCS_COMPLEX forcing_fields[3];
            get_forcing_fields(index, fields_global, forcing_fields);
            add_forcing_explicit(index, dt, time, step, forcing_fields, terms);

            // Measure the forcing contribution to the divergence-free dynamics.
            const Wavevector k = get_wavevector(index);
            project_vector(k, k.squared_norm(), terms);
#endif
        }

        // Load velocity for rate calculations
        FLUCS_COMPLEX velocity[3];
        load_vector(index, fields_global, velocity);

        // Note the sign due to the budget conventions used by the solver
        if constexpr (invariant == Energy) {
            return -real_inner_product(velocity, terms);
        } else {
            // Compute vorticity.
            const Wavevector k = get_wavevector(index);
            FLUCS_COMPLEX vorticity[3];
            fourier_curl(k, velocity, vorticity);

            // Helicity
            if constexpr (invariant == Helicity)
                return -2 * real_inner_product(vorticity, terms);

            // Enstrophy
            FLUCS_COMPLEX curl_terms[3];
            fourier_curl(k, terms, curl_terms);
            return -real_inner_product(vorticity, curl_terms);
        }
    }
};

// Compute squared divergence or gradient magnitudes for one mode.
template<bool divergence>
struct GradientNorm_Functor {
    const FLUCS_COMPLEX (* __restrict__ fields_global)[HALFSIZE];

    __device__ __forceinline__ FLUCS_FLOAT operator()(const size_t index) const {
        // Wavenumber and velocity
        const Wavevector k = get_wavevector(index);
        FLUCS_COMPLEX velocity[3];
        load_vector(index, fields_global, velocity);

        // Squared divergence
        if constexpr (divergence) {
            const FLUCS_COMPLEX k_dot_u =
                k.z * velocity[0] + k.x * velocity[1] + k.y * velocity[2];
            return k_dot_u.real() * k_dot_u.real()
                 + k_dot_u.imag() * k_dot_u.imag();
        }

        // Squared norm of the full velocity gradient: |k|^2 |u|^2.
        return k.squared_norm() * real_inner_product(velocity, velocity);
    }
};
