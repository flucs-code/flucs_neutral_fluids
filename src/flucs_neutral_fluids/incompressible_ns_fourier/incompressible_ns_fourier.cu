// Rotating incompressible Navier–Stokes in advective units.
#include "flucs/solvers/fourier/fourier_system.cuh"

////////////////////////////////////////////////////////////////////////////////
// Local Fourier vector operations (component order z, x, y)
////////////////////////////////////////////////////////////////////////////////

struct Wavevector {
    FLUCS_FLOAT z, x, y;

    __device__ __forceinline__ FLUCS_FLOAT squared_norm() const {
        return z * z + x * x + y * y;
    }
};

__device__ __forceinline__ Wavevector get_wavevector(const size_t index) {
    const auto indices = get_indices3d<NZ, NX, HALF_NY>(index);
    return {kz_from_ikz(indices.ikz), kx_from_ikx(indices.ikx),
            ky_from_iky(indices.iky)};
}

template<typename A, typename B, typename C>
__device__ __forceinline__ void cross_product(
    const A (&a)[3], const B (&b)[3], C (&result)[3]
) {
    result[0] = a[1] * b[2] - a[2] * b[1];
    result[1] = a[2] * b[0] - a[0] * b[2];
    result[2] = a[0] * b[1] - a[1] * b[0];
}

// For the zero mode the Helmholtz projector is the identity.
template<typename T>
__device__ __forceinline__ void project_vector(
    const Wavevector k, const FLUCS_FLOAT k2, T* vector
) {
    if (k2 == 0)
        return;

    const T parallel = (k.z * vector[0] + k.x * vector[1] + k.y * vector[2]) / k2;
    vector[0] -= k.z * parallel;
    vector[1] -= k.x * parallel;
    vector[2] -= k.y * parallel;
}

__device__ __forceinline__ void spectral_curl(
    const Wavevector k, const FLUCS_COMPLEX (&vector)[3],
    FLUCS_COMPLEX (&curl)[3]
) {
    const FLUCS_COMPLEX derivatives[3] = {{0, k.z}, {0, k.x}, {0, k.y}};
    cross_product(derivatives, vector, curl);
}

__device__ __forceinline__ void load_vector(
    const size_t index, const FLUCS_COMPLEX fields_global[NUMBER_OF_FIELDS][HALFSIZE],
    FLUCS_COMPLEX (&velocity)[3]
) {
    #pragma unroll
    for (int component = 0; component < 3; ++component)
        velocity[component] = fields_global[component][index];
}

extern "C" {

////////////////////////////////////////////////////////////////////////////////
// Evolution
////////////////////////////////////////////////////////////////////////////////

__global__ void project_vector_field(
    FLUCS_COMPLEX fields_global[NUMBER_OF_FIELDS][HALFSIZE]
) {
    const size_t index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= HALFSIZE)
        return;

    const Wavevector k = get_wavevector(index);
    FLUCS_COMPLEX vector[3];
    load_vector(index, fields_global, vector);
    project_vector(k, k.squared_norm(), vector);

    #pragma unroll
    for (int component = 0; component < 3; ++component)
        fields_global[component][index] = vector[component];
}

__device__ void get_linear_matrix(
    const size_t index, const FLUCS_FLOAT dt, const double current_time,
    const long long current_step,
    FLUCS_COMPLEX matrix[NUMBER_OF_FIELDS][NUMBER_OF_FIELDS]
) {
    const Wavevector k = get_wavevector(index);
    const FLUCS_FLOAT k2 = k.squared_norm();
    const FLUCS_FLOAT coriolis[3] = {
        (FLUCS_FLOAT)CORIOLIS_Z, (FLUCS_FLOAT)CORIOLIS_X, (FLUCS_FLOAT)CORIOLIS_Y
    };

    // Apply P C P to each basis vector. The propagator evolves exp(-dt L).
    #pragma unroll
    for (int column = 0; column < NUMBER_OF_FIELDS; ++column) {
        FLUCS_FLOAT basis[3] = {};
        FLUCS_FLOAT rotation[3];
        basis[column] = 1;
        project_vector(k, k2, basis);
        cross_product(coriolis, basis, rotation);
        project_vector(k, k2, rotation);

        #pragma unroll
        for (int row = 0; row < NUMBER_OF_FIELDS; ++row)
            matrix[row][column] = rotation[row];

        matrix[column][column] += VISCOSITY * k2;
    }
}

__global__ void find_derivatives(
    const FLUCS_COMPLEX fields_global[NUMBER_OF_FIELDS][HALFSIZE],
    FLUCS_COMPLEX derivatives_global[NUMBER_OF_DFT_DERIVATIVES][HALFSIZE]
) {
    const size_t index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= HALFSIZE)
        return;

    FLUCS_COMPLEX velocity[3] = {};
    FLUCS_COMPLEX vorticity[3] = {};
    if (!is_mode_padded(index)) {
        load_vector(index, fields_global, velocity);
        spectral_curl(get_wavevector(index), velocity, vorticity);
    }

    #pragma unroll
    for (int component = 0; component < 3; ++component) {
        derivatives_global[component][index] = velocity[component];
        derivatives_global[component + 3][index] = vorticity[component];
    }
}

__global__ void find_nonlinear_bits(
    const FLUCS_FLOAT derivatives_global[NUMBER_OF_DFT_DERIVATIVES][FULLSIZE],
    FLUCS_FLOAT products_global[NUMBER_OF_DFT_BITS][FULLSIZE],
    const bool calculate_cfl, FLUCS_FLOAT* cfl_rate_global
) {
    const size_t index = blockDim.x * blockIdx.x + threadIdx.x;
    const bool in_bounds = index < FULLSIZE;
    FLUCS_FLOAT velocity[3] = {};
    if (in_bounds) {
        #pragma unroll
        for (int component = 0; component < 3; ++component)
            velocity[component] = derivatives_global[component][index];
    }

    // Out-of-bounds threads must still participate in the block reduction.
    if (calculate_cfl) {
        const FLUCS_FLOAT rate = flucs_fabs(velocity[0]) * (NZ_UNPADDED / LZ)
                               + flucs_fabs(velocity[1]) * (NX_UNPADDED / LX)
                               + flucs_fabs(velocity[2]) * (NY_UNPADDED / LY);
        update_cfl(rate, cfl_rate_global);
    }
    if (!in_bounds)
        return;

    // Derivatives and products can alias. Load all inputs before storing.
    FLUCS_FLOAT vorticity[3], product[3];
    #pragma unroll
    for (int component = 0; component < 3; ++component)
        vorticity[component] = derivatives_global[component + 3][index];
    cross_product(velocity, vorticity, product);

    #pragma unroll
    for (int component = 0; component < 3; ++component)
        products_global[component][index] = product[component];
}

__device__ void add_nonlinear_terms(
    const size_t index, const FLUCS_FLOAT dt, const double current_time,
    const long long current_step,
    const FLUCS_COMPLEX dft_bits_global[NUMBER_OF_DFT_BITS][HALFSIZE],
    FLUCS_COMPLEX explicit_terms[NUMBER_OF_FIELDS]
) {
    if (index == 0 || is_mode_padded(index))
        return;

    const Wavevector k = get_wavevector(index);
    FLUCS_COMPLEX product[3];
    load_vector(index, dft_bits_global, product);
    project_vector(k, k.squared_norm(), product);

    // P(u × ω) belongs on the right; flucs accumulates left-hand-side terms.
    #pragma unroll
    for (int component = 0; component < NUMBER_OF_FIELDS; ++component)
        explicit_terms[component] -= DFT_FULLSIZE_FACTOR * product[component];
}

__device__ void complete_timestep_stage(
    const size_t index, const FLUCS_FLOAT dt, const double current_time,
    const long long current_step, FLUCS_COMPLEX fields[NUMBER_OF_FIELDS]
) {
    if (index == 0) {
        #pragma unroll
        for (int component = 0; component < NUMBER_OF_FIELDS; ++component)
            fields[component] = 0;
        return;
    }

    const Wavevector k = get_wavevector(index);
    project_vector(k, k.squared_norm(), fields);
}

} // extern "C"

////////////////////////////////////////////////////////////////////////////////
// Scalar diagnostic contributions
////////////////////////////////////////////////////////////////////////////////

enum Invariant { Energy, Helicity, Enstrophy };

__device__ __forceinline__ FLUCS_FLOAT real_inner_product(
    const FLUCS_COMPLEX (&a)[3], const FLUCS_COMPLEX (&b)[3]
) {
    FLUCS_FLOAT result = 0;
    #pragma unroll
    for (int component = 0; component < 3; ++component)
        result += a[component].real() * b[component].real()
                + a[component].imag() * b[component].imag();
    return result;
}

template<Invariant invariant>
struct Invariant_Functor {
    const FLUCS_COMPLEX (* __restrict__ fields_global)[HALFSIZE];

    __device__ __forceinline__ FLUCS_FLOAT operator()(const size_t index) const {
        FLUCS_COMPLEX velocity[3];
        load_vector(index, fields_global, velocity);
        if constexpr (invariant == Energy) {
            return (FLUCS_FLOAT)0.5 * real_inner_product(velocity, velocity);
        } else {
            FLUCS_COMPLEX vorticity[3];
            spectral_curl(get_wavevector(index), velocity, vorticity);
            if constexpr (invariant == Helicity)
                return real_inner_product(velocity, vorticity);
            return (FLUCS_FLOAT)0.5 * real_inner_product(vorticity, vorticity);
        }
    }
};

template<Invariant invariant>
struct Viscosity_Functor {
    const FLUCS_COMPLEX (* __restrict__ fields_global)[HALFSIZE];

    __device__ __forceinline__ FLUCS_FLOAT operator()(const size_t index) const {
        return -2 * (FLUCS_FLOAT)VISCOSITY * get_wavevector(index).squared_norm()
                 * Invariant_Functor<invariant>{fields_global}(index);
    }
};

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

template<Invariant invariant, bool nonlinear>
struct ExplicitRate_Functor {
    const FLUCS_COMPLEX (* __restrict__ fields_global)[HALFSIZE];
    const FLUCS_COMPLEX (* __restrict__ dft_bits_global)[HALFSIZE];
    const FLUCS_FLOAT dt;
    const double time;
    const long long step;

    __device__ __forceinline__ FLUCS_FLOAT operator()(const size_t index) const {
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
#endif
        }

        FLUCS_COMPLEX velocity[3];
        load_vector(index, fields_global, velocity);
        if constexpr (invariant == Energy) {
            return -real_inner_product(velocity, terms);
        } else {
            const Wavevector k = get_wavevector(index);
            FLUCS_COMPLEX vorticity[3];
            spectral_curl(k, velocity, vorticity);
            if constexpr (invariant == Helicity)
                return -2 * real_inner_product(vorticity, terms);

            FLUCS_COMPLEX curl_terms[3];
            spectral_curl(k, terms, curl_terms);
            return -real_inner_product(vorticity, curl_terms);
        }
    }
};

template<bool divergence>
struct GradientNorm_Functor {
    const FLUCS_COMPLEX (* __restrict__ fields_global)[HALFSIZE];

    __device__ __forceinline__ FLUCS_FLOAT operator()(const size_t index) const {
        const Wavevector k = get_wavevector(index);
        FLUCS_COMPLEX velocity[3];
        load_vector(index, fields_global, velocity);
        if constexpr (divergence) {
            const FLUCS_COMPLEX longitudinal =
                k.z * velocity[0] + k.x * velocity[1] + k.y * velocity[2];
            return longitudinal.real() * longitudinal.real()
                 + longitudinal.imag() * longitudinal.imag();
        }
        return k.squared_norm() * real_inner_product(velocity, velocity);
    }
};
