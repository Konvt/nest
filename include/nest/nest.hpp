// This code is licensed under the MIT License.
// Please see the LICENSE file in the root of the repository for the full license text.
// Copyright (c) 2026 Konvt
#ifndef NEST_HIVE_HPP
#define NEST_HIVE_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#if defined( __x86_64__ ) || defined( __i386__ )
# include <immintrin.h>
#endif

#ifdef NEST_DEBUG
# include <format>
# if defined( _MSC_VER )
#  define NEST_FORCEINLINE [[msvc::noinline]] inline
# elif defined( __clang__ )
#  define NEST_FORCEINLINE [[clang::noinline]] inline
# elif defined( __GNUC__ )
#  define NEST_FORCEINLINE [[gnu::noinline]] inline
# else
#  define NEST_FORCEINLINE inline
# endif
#else
# if defined( _MSC_VER )
#  define NEST_FORCEINLINE [[msvc::forceinline]]
# elif defined( __clang__ )
#  define NEST_FORCEINLINE [[clang::always_inline]] inline
# elif defined( __GNUC__ )
#  define NEST_FORCEINLINE [[gnu::always_inline]] inline
# else
#  define NEST_FORCEINLINE inline
# endif
#endif

namespace nest {
  namespace details {
    namespace traits {
      // same as libc++
      template<typename Alloc, typename Tp, typename... Args>
      concept AllocatorTriviallyConstructible =
        !requires( Alloc& alloc ) { alloc.construct( std::declval<Tp*>(), std::declval<Args>()... ); };

      template<typename Alloc, typename Tp>
      concept AllocatorTriviallyDestructible =
        !requires( Alloc& alloc ) { alloc.destroy( std::declval<Tp*>() ); };
    } // namespace traits

    namespace utils {
      template<std::integral Integer, std::size_t Ext>
      constexpr bool all_zero( std::span<Integer, Ext> rg ) noexcept
      {
#if defined( __AVX512F__ ) || defined( __AVX2__ ) || defined( __SSE4_1__ )
        if ( !std::is_constant_evaluated() ) {
# if defined( __AVX512F__ )
          constexpr std::size_t V     = 64 / sizeof( Integer );
          constexpr std::size_t GROUP = 2 * V; // after testing on Zen4 with random data
# elif defined( __AVX2__ )
          constexpr std::size_t V     = 32 / sizeof( Integer );
          constexpr std::size_t GROUP = 4 * V;
# else
          constexpr std::size_t V     = 16 / sizeof( Integer );
          constexpr std::size_t GROUP = 4 * V;
# endif

          std::size_t i = 0;
          // Probe four SIMD vectors per iteration to reduce loop overhead.
          for ( ; i + GROUP <= rg.size(); i += GROUP ) {
# if defined( __AVX512F__ )
            const __m512i a = _mm512_loadu_si512( rg.data() + i );
            const __m512i b = _mm512_loadu_si512( rg.data() + i + V );

            if ( _mm512_test_epi64_mask( a, a ) || _mm512_test_epi64_mask( b, b ) )
# elif defined( __AVX2__ )
            const __m256i a = _mm256_loadu_si256( reinterpret_cast<const __m256i*>( rg.data() + i ) );
            const __m256i b = _mm256_loadu_si256( reinterpret_cast<const __m256i*>( rg.data() + i + V ) );
            const __m256i c = _mm256_loadu_si256( reinterpret_cast<const __m256i*>( rg.data() + i + 2 * V ) );
            const __m256i d = _mm256_loadu_si256( reinterpret_cast<const __m256i*>( rg.data() + i + 3 * V ) );

            if ( !_mm256_testz_si256( a, a ) || !_mm256_testz_si256( b, b ) || !_mm256_testz_si256( c, c )
                 || !_mm256_testz_si256( d, d ) )
# else
            const __m128i a = _mm_loadu_si128( reinterpret_cast<const __m128i*>( rg.data() + i ) );
            const __m128i b = _mm_loadu_si128( reinterpret_cast<const __m128i*>( rg.data() + i + V ) );
            const __m128i c = _mm_loadu_si128( reinterpret_cast<const __m128i*>( rg.data() + i + 2 * V ) );
            const __m128i d = _mm_loadu_si128( reinterpret_cast<const __m128i*>( rg.data() + i + 3 * V ) );

            if ( !_mm_testz_si128( a, a ) || !_mm_testz_si128( b, b ) || !_mm_testz_si128( c, c )
                 || !_mm_testz_si128( d, d ) )
# endif
              return false;
          }

          for ( ; i + V <= rg.size(); i += V ) {
# if defined( __AVX512F__ )
            const __m512i v = _mm512_loadu_si512( rg.data() + i );
            if ( _mm512_test_epi64_mask( v, v ) )
# elif defined( __AVX2__ )
            const __m256i v = _mm256_loadu_si256( reinterpret_cast<const __m256i*>( rg.data() + i ) );
            if ( !_mm256_testz_si256( v, v ) )
# else
            const __m128i v = _mm_loadu_si128( reinterpret_cast<const __m128i*>( rg.data() + i ) );
            if ( !_mm_testz_si128( v, v ) )
# endif
              return false;
          }

          while ( i < rg.size() ) {
            if ( rg[i++] != 0 )
              return false;
          }

          return true;
        }
#endif

        // If SIMD is enabled, this code will be removed as it is dead code.
        return std::ranges::all_of( rg, []( auto num ) noexcept { return num == 0; } );
        // Actually we are waiting for `std::simd`.
      }

      template<typename To, typename From>
      NEST_FORCEINLINE To* launder_as( From ptr ) noexcept
      {
        static_assert( !std::is_void_v<To>, "launder_as cannot produce a void*" );
        using Source = std::pointer_traits<From>::element_type;
        if constexpr ( std::is_same_v<std::remove_cv_t<To>, char>
                       || std::is_same_v<std::remove_cv_t<To>, unsigned char>
                       || std::is_same_v<std::remove_cv_t<To>, std::byte>
                       || std::is_same_v<std::remove_cv_t<To>, std::remove_cv_t<Source>> || requires {
                            requires std::integral<Source> && std::integral<To>
                                       && !( std::same_as<std::remove_cv_t<To>, bool>
                                             || std::same_as<std::remove_cv_t<Source>, bool> );
                            requires std::same_as<std::make_unsigned_t<std::remove_cv_t<To>>,
                                                  std::make_unsigned_t<std::remove_cv_t<Source>>>;
                          } )
          return reinterpret_cast<To*>( std::to_address( ptr ) );
        else
          return std::launder( reinterpret_cast<To*>( std::to_address( ptr ) ) );
      }

      /**
       * Converts a pointer-like object `ptr` to a pointer-like type `To`.
       *
       * The conversion is performed as follows:
       * * If `ptr` can be `static_cast` to `To`, that conversion is used.
       * * Otherwise, if `To` is a raw pointer type, the address returned by
       *   `std::to_address(ptr)` is `reinterpret_cast` to `To`.
       * * Otherwise, the address returned by `std::to_address(ptr)` is converted
       *   to `std::pointer_traits<To>::element_type*`, laundered, and dereferenced
       *   to obtain a reference to the target object. That reference is then
       *   passed to `std::pointer_traits<To>::pointer_to` to construct `To`.
       *
       * * In the last case, the storage referenced by `ptr` shall already contain
       *   a valid object of `std::pointer_traits<To>::element_type`, unless that
       *   type is `std::byte`, `char`, or `unsigned char`; otherwise, the behavior
       *   is undefined.
       */
      template<typename To, typename From>
        requires( !std::is_convertible_v<From, To> )
      NEST_FORCEINLINE constexpr To pointer_cast( From ptr )
      { // If the From is a pointer with element_type `void`,
        // use `launder_as` or any other conversion instead of `pointer_cast`.
        static_assert( !std::is_void_v<std::remove_pointer_t<std::decay_t<From>>>,
                       "pointer_cast cannot understand the actual target of a void*" );
        using Target = std::pointer_traits<To>::element_type;
        if ( ptr == nullptr ) [[unlikely]]
          return static_cast<To>( nullptr );
        if constexpr ( std::is_constructible_v<To, From> )
          return static_cast<To>( ptr );
        else if constexpr ( requires { static_cast<To>( std::to_address( ptr ) ); } )
          return static_cast<To>( std::to_address( ptr ) );
        else if constexpr ( std::is_pointer_v<To> )
          return reinterpret_cast<To>( std::to_address( ptr ) );
        else if constexpr ( requires { static_cast<Target*>( std::to_address( ptr ) ); } )
          return std::pointer_traits<To>::pointer_to( *static_cast<Target*>( std::to_address( ptr ) ) );
        else
          // We cannot detect whether the `pointer_traits` is a user-provided specialization,
          // so we have to create a fancy pointer following the standard.
          // If so, we can detect whether the `pointer_to` is trivial, then directly invoke the ctor of To.
          // Therefore, we must require that ptr must point to an address where a Target already exists.
          return std::pointer_traits<To>::pointer_to( *launder_as<Target>( ptr ) );
      }
      // If the From is To, or From can implicitly convert to To, match this overload.
      template<typename To>
      NEST_FORCEINLINE constexpr To pointer_cast( To ptr ) noexcept
      { return ptr; }

      template<typename Act, typename Ex>
      NEST_FORCEINLINE constexpr decltype( auto ) attempt( Act&& action, Ex&& on_exception )
      {
#ifdef __cpp_exceptions
        try {
#endif
          return std::invoke( std::forward<Act>( action ) );
#ifdef __cpp_exceptions
        } catch ( ... ) {
          std::invoke( std::forward<Ex>( on_exception ) );
          throw;
        }
#else
        (void)on_exception;
#endif
      }
      template<typename Act, typename Ex, typename Fin>
      NEST_FORCEINLINE constexpr decltype( auto ) attempt( Act&& action, Ex&& on_exception, Fin&& finally )
      {
        struct AtExit {
          // The destruction of arguments are later than local variables.
          Fin& fin;
          ~AtExit() noexcept( std::is_nothrow_invocable_v<Fin> ) { std::invoke( std::forward<Fin>( fin ) ); }
        } guard { finally };
#ifdef __cpp_exceptions
        try {
#endif
          return std::invoke( std::forward<Act>( action ) );
#ifdef __cpp_exceptions
        } catch ( ... ) {
          std::invoke( std::forward<Ex>( on_exception ) );
          throw;
        }
#else
        (void)on_exception;
#endif
      }

      template<typename Act, typename Fin>
      NEST_FORCEINLINE constexpr decltype( auto ) ensure( Act&& action, Fin&& finally )
      {
        struct AtExit {
          Fin& fin;
          constexpr ~AtExit() noexcept( std::is_nothrow_invocable_v<Fin> )
          { std::invoke( std::forward<Fin>( fin ) ); }
        } guard { finally };
        return std::invoke( std::forward<Act>( action ) );
      }

      template<typename Alloc>
      class AllocatorCell {
#if defined( _MSC_VER )
        [[msvc::no_unique_address]]
#else
        [[no_unique_address]]
#endif
        Alloc alloc_;

        static constexpr bool _is_pocca =
          std::allocator_traits<Alloc>::propagate_on_container_copy_assignment::value;
        static constexpr bool _is_pocma =
          std::allocator_traits<Alloc>::propagate_on_container_move_assignment::value;
        static constexpr bool _is_pocs = std::allocator_traits<Alloc>::propagate_on_container_swap::value;

      protected:
        template<typename... Args>
          requires std::constructible_from<Alloc, Args...>
        constexpr AllocatorCell( Args&&... args )
          noexcept( std::is_nothrow_constructible<Alloc, Args...>::value )
          : alloc_ { std::forward<Args>( args )... }
        {}

        constexpr AllocatorCell()                  = default;
        constexpr AllocatorCell( AllocatorCell&& ) = default;

        constexpr AllocatorCell( const AllocatorCell& other )
          noexcept( std::is_nothrow_copy_constructible_v<Alloc> )
          : alloc_ { std::allocator_traits<Alloc>::select_on_container_copy_construction( other.alloc_ ) }
        {}

        NEST_FORCEINLINE constexpr void pocca( const Alloc& alloc )
          noexcept( !_is_pocca || std::is_nothrow_copy_assignable_v<Alloc> )
        {
          if constexpr ( _is_pocca )
            alloc_ = alloc;
        }
        NEST_FORCEINLINE constexpr void pocma( Alloc&& alloc )
          noexcept( !_is_pocma || std::is_nothrow_move_assignable_v<Alloc> )
        {
          if constexpr ( _is_pocma )
            alloc_ = std::move( alloc );
        }
        NEST_FORCEINLINE constexpr void pocs( Alloc& alloc )
          noexcept( !_is_pocs || std::is_nothrow_swappable_v<Alloc> )
        {
          // Calling swap is UB when the allocator does not satisfy POCS and the allocators are not equal.
          assert( _is_pocs || alloc_ == alloc );
          if constexpr ( _is_pocs )
            std::ranges::swap( alloc_, alloc );
        }

        NEST_FORCEINLINE constexpr Alloc& allocator() & noexcept { return alloc_; }
        NEST_FORCEINLINE constexpr const Alloc& allocator() const& noexcept { return alloc_; }
        NEST_FORCEINLINE constexpr Alloc&& allocator() && noexcept { return std::move( alloc_ ); }
        NEST_FORCEINLINE constexpr const Alloc&& allocator() const&& noexcept { return std::move( alloc_ ); }

      public:
        constexpr ~AllocatorCell() = default;

        AllocatorCell& operator=( const AllocatorCell& ) = delete;
        AllocatorCell& operator=( AllocatorCell&& )      = delete;

        constexpr Alloc get_allocator() const noexcept { return alloc_; }
      };

      template<typename First, typename Second, typename... Rests>
      struct SoALayout {
        using size_type   = std::size_t;
        // Used to control the number of elements in an array for different types
        using scheme_type = std::array<size_type, sizeof...( Rests ) + 2>;

        static constexpr size_type alignment =
          (std::ranges::max)( { alignof( First ), alignof( Second ), alignof( Rests )... } );

        struct alignas( alignment ) value_type {};
        static_assert( std::is_trivially_destructible_v<value_type> );

        template<typename Alloc>
        using rebind_alloc = std::allocator_traits<Alloc>::template rebind_alloc<value_type>;
        template<typename Alloc>
        using rebind_traits = std::allocator_traits<Alloc>::template rebind_traits<value_type>;

      private:
        /// @param alignment It must be a power of 2.
        static constexpr size_type padding( size_type current, size_type base, size_type alignment ) noexcept
        { return -( base + current ) & ( alignment - 1 ); }

      public:
        /// @return std::array Return all the SoA array offsets except for First.
        ///         The offset of First is always 0.
        static constexpr auto split( const scheme_type& scheme, std::uintptr_t base ) noexcept
        {
          std::array<size_type, 1 + sizeof...( Rests )> layout;

          size_type current      = sizeof( First ) * scheme[0];
          size_type layout_index = 0;
          size_type scheme_index = 1;

          layout[layout_index++] = ( current += padding( current, base, alignof( Second ) ) );
          current += sizeof( Second ) * scheme[scheme_index++];

          ( ( layout[layout_index++] = ( current += padding( current, base, alignof( Rests ) ) ),
              current += sizeof( Rests ) * scheme[scheme_index++] ),
            ... );

          return layout;
        }
        // Precondition:
        // * The allocation size represented by count is representable by `size_type`.
        // Return the allocation size (in units of the number of `value_type`).
        static constexpr size_type allocation( const scheme_type& scheme ) noexcept
        {
#if 0
          // The algorithm performs byte calculations based on the alignment of the first element.
          // In the vast majority of test scenarios, the number of bytes it requires is either
          // equal to that of allocation with the maximum alignment or greater than that of allocation
          // with the maximum alignment; only in very few cases does it
          // require fewer bytes than allocation with the maximum alignment.
          // Therefore, even though using the maximum alignment may place greater
          // lookup pressure on the allocator, we still adopt allocation with the maximum alignment.
          return [&]<std::size_t... Is>( std::index_sequence<Is...> ) noexcept {
            constexpr size_type alignments[] { alignof( Second ), alignof( Rests )... };
            const size_type sizes[] { sizeof( Second ) * scheme[1], ( sizeof( Rests ) * scheme[Is + 2] )... };
            // All alignments are powers of 2, so their LCM equals their maximum.
            constexpr size_type period =
              (std::ranges::max)( { alignof( First ), alignof( Second ), alignof( Rests )... } );

            // Find the worst-case allocation size.
            size_type maximum = 0;
            for ( size_type base = 0; base < period; base += alignof( First ) )
              maximum =
                (std::max)( maximum,
                            std::accumulate(
                              std::ranges::begin( alignments ),
                              std::ranges::end( alignments ),
                              sizeof( First ) * scheme[0],
                              [&, size = std::ranges::begin( sizes )]( auto acc,
                                                                       auto alignment ) mutable noexcept {
                                return acc + padding( acc, base, alignment ) + *( size++ );
                              } ) );

            return ( maximum + sizeof( value_type ) - 1 ) / sizeof( value_type );
          }( std::make_index_sequence<sizeof...( Rests )>() );
#else
          size_type current      = sizeof( First ) * scheme[0];
          size_type scheme_index = 1;

          current = ( current + alignof( Second ) - 1 ) & ~( alignof( Second ) - 1 );
          current += sizeof( Second ) * scheme[scheme_index++];

          ( ( current = ( current + alignof( Rests ) - 1 ) & ~( alignof( Rests ) - 1 ),
              current += sizeof( Rests ) * scheme[scheme_index++] ),
            ... );

          return ( current + sizeof( value_type ) - 1 ) / sizeof( value_type );
#endif
        }
        template<typename Alloc>
        static constexpr auto allocate( Alloc& alloc, scheme_type scheme )
        {
          static_assert( std::is_same_v<value_type, typename std::allocator_traits<Alloc>::value_type> );
          return std::allocator_traits<Alloc>::allocate( alloc, allocation( scheme ) );
        }
        template<typename Alloc>
        static void deallocate( Alloc& alloc, auto ptr, scheme_type scheme ) noexcept
        {
          static_assert( std::is_same_v<value_type, typename std::allocator_traits<Alloc>::value_type> );
          using Resource = std::allocator_traits<Alloc>::pointer;
          std::allocator_traits<Alloc>::deallocate( alloc,
                                                    pointer_cast<Resource>( ptr ),
                                                    allocation( scheme ) );
        }

        /// @return std::array Return all the SoA array offsets except for First.
        ///         The offset of First is always 0.
        static constexpr auto split( size_type count, std::uintptr_t base ) noexcept
        {
          scheme_type scheme;
          std::ranges::fill( scheme, count );
          return split( scheme, base );
        }
        // Precondition:
        // * The allocation size represented by count is representable by `size_type`.
        // Return the allocation size (in units of the number of `value_type`).
        static constexpr size_type allocation( size_type count ) noexcept
        {
          scheme_type scheme;
          std::ranges::fill( scheme, count );
          return allocation( scheme );
        }
        template<typename Alloc>
        static constexpr auto allocate( Alloc& alloc, size_type count )
        {
          static_assert( std::is_same_v<value_type, typename std::allocator_traits<Alloc>::value_type> );
          return std::allocator_traits<Alloc>::allocate( alloc, allocation( count ) );
        }
        template<typename Alloc>
        static void deallocate( Alloc& alloc, auto ptr, size_type count ) noexcept
        {
          static_assert( std::is_same_v<value_type, typename std::allocator_traits<Alloc>::value_type> );
          using Resource = std::allocator_traits<Alloc>::pointer;
          std::allocator_traits<Alloc>::deallocate( alloc,
                                                    pointer_cast<Resource>( ptr ),
                                                    allocation( count ) );
        }
      };
    } // namespace utils
  } // namespace details

  struct HiveLimits {
    std::size_t min, max;

    constexpr HiveLimits( std::size_t minimum, std::size_t maximum ) noexcept
      : min { minimum }, max { maximum }
    { assert( min <= max ); }
  };

  template<typename Tp, typename Alloc = std::allocator<Tp>>
  class Hive : public details::utils::AllocatorCell<Alloc> {
    using AllocCell = details::utils::AllocatorCell<Alloc>;
    using Skipfield =
      // The out-of-bounds check in Iterator will rely on the selection criteria of Skipfield.
      std::conditional_t<( sizeof( Tp ) > 8 || alignof( Tp ) > 8 ), std::uint_least16_t, std::uint_least8_t>;

    struct Index {
      static constexpr Skipfield npos = ( std::numeric_limits<Skipfield>::max )();

      Skipfield prev = npos;
      Skipfield next = npos;
    };

    union Entry {
      Index index = {};
      Tp data;

      constexpr Entry() = default;

      constexpr ~Entry()
        requires std::is_trivially_destructible_v<Tp>
      = default;
      constexpr ~Entry() noexcept {}

      Entry( const Entry& )            = delete;
      Entry& operator=( const Entry& ) = delete;

      constexpr Entry( Index idx ) noexcept : index { idx } {}
      constexpr Entry( const Tp& item ) noexcept( std::is_nothrow_copy_constructible_v<Tp> ) : data { item }
      {}
      constexpr Entry( Tp&& item ) noexcept( std::is_nothrow_move_constructible_v<Tp> )
        : data { std::move( item ) }
      {}

      template<typename... Args>
      // Avoid ambiguity with the default constructor
      constexpr Entry( std::in_place_t, Args&&... args )
        noexcept( std::is_nothrow_constructible_v<Tp, Args...> )
        : data { std::forward<Args>( args )... }
      { static_assert( std::is_constructible_v<Tp, Args...> ); }
    };

    struct Block;

    using Item =
      std::pointer_traits<typename std::allocator_traits<Alloc>::void_pointer>::template rebind<Entry>;
    using Ramp =
      std::pointer_traits<typename std::allocator_traits<Alloc>::void_pointer>::template rebind<Skipfield>;
    using Chunk =
      std::pointer_traits<typename std::allocator_traits<Alloc>::void_pointer>::template rebind<Block>;
    // The practice of binding from void_pointer is referenced from:
    // clang-format off
    // https://github.com/llvm/llvm-project/blob/1a98fb58f43874e338abf1510f2e3620d2d0f89a/libcxx/include/__hash_table#L641
    // clang-format on

    // This type is merely used as a parameter and has no actual meaning.
    struct BiList {
      Chunk head = nullptr;
      Chunk tail = nullptr;
    };

    // Even if we use a SoALayout calculator, since the alignment of Skipfield is either 1 or 2,
    // and the alignment of Skipfield is 2 only when the alignment of Tp exceeds 8,
    // the skipfield array must be tightly adjacent to the element array—meaning
    // there is **0-byte** padding (see method `allocate`).
    // Therefore, if the address of an element pointer is greater than or equal to the address of skipfield,
    // it can be considered as exceeding the representation range of the current block.
    // This design also comes from the plf::hive.
    struct Block {
      Ramp skipfield = nullptr;
      Item element   = nullptr;

      Skipfield first_hole = Index::npos;
      Skipfield occupied   = 0;
      Skipfield capacity   = 0;

      // nullptr marks the front of the block chain.
      // This field in the first node will always point to the tail node.
      Chunk prev = nullptr;
      // nullptr marks the end of the block chain.
      Chunk next = nullptr;

      // nullptr marks the front of the hollow chain.
      Chunk prev_hollow = nullptr;
      // nullptr marks the end of the hollow chain.
      Chunk next_hollow = nullptr;
    };

    using Layout    = details::utils::SoALayout<Block, Entry, Skipfield>;
    using AreaAlloc = Layout::template rebind_alloc<Alloc>;
    // We bind it this way because `SoALayout` directly uses the alignment of the first type
    // as the base alignment for allocating memory blocks,
    // but the `Block` needs a pointer to a recursive type.
    // If we do not bind it to `void_pointer`, we will inevitably end up instantiating an incomplete type.
    static_assert(
      std::is_same_v<Chunk,
                     typename std::pointer_traits<
                       typename std::allocator_traits<AreaAlloc>::pointer>::template rebind<Block>>,
      "allocator does not rebind pointers consistently with pointer_traits" );

    static constexpr auto max_default_capacity() noexcept
    { // Capacity limit calculation follows the reference implementation of P0447 (plf::hive).
      return static_cast<Skipfield>(
        (std::min<size_type>)( { 8192u,
                                 ( std::numeric_limits<Skipfield>::max )() - 1u,
                                 std::allocator_traits<Alloc>::max_size( {} ) } ) );
    }
    static constexpr auto min_default_capacity() noexcept
    {
      return (std::max<Skipfield>)( 8u,
                                    (std::min<size_type>)( ( ( sizeof( Hive ) + sizeof( Block ) ) * 2 )
                                                             / sizeof( Entry ),
                                                           max_default_capacity() ) );
    }

    template<bool Const>
    class Iterator {
      friend class Filler;
      friend Hive;

      Ramp skipfield_ = nullptr;
      Item element_   = nullptr;
      Chunk block_    = nullptr;

      // Detect whether the iterator is at the end of the current block.
      NEST_FORCEINLINE bool exhausted() const noexcept
      {
        return details::utils::pointer_cast<const void*>( element_ )
            >= details::utils::pointer_cast<const void*>( block_->skipfield );
      }
      // The rest length of the current block.
      NEST_FORCEINLINE constexpr Skipfield rest() const noexcept
      { // Regarding the alignment and padding filling issues,
        // please refer to the comments of the `allocate` method for details.
        assert( exhausted() == false );
        return static_cast<Skipfield>( ( details::utils::pointer_cast<const std::byte*>( block_->skipfield )
                                         - details::utils::pointer_cast<const std::byte*>( element_ ) )
                                       / sizeof( Entry ) );
      }
      NEST_FORCEINLINE constexpr Skipfield offset() const noexcept
      { return static_cast<Skipfield>( skipfield_ - block_->skipfield ); }

      // This method will not automatically advance the iterator to the next block.
      // And it will return a boolean indicating whether the iterator is still valid.
      constexpr bool advance() noexcept
      { // Regarding the reason why "incrementing when pointing to the last element of the array
        // does not cause the skipfield_ pointer to go out of bounds",
        // please refer to the comments within the `allocate` method.
        element_ += *( ++skipfield_ ) + 1;
        if ( !exhausted() ) [[likely]] {
          skipfield_ += *skipfield_;
          return true;
        }
        return false;
      }

      // Advance the iterator by the sepcified number of steps, it will automatically skip over the hole.
      // This function **assumes** that:
      // the target position must be either a hole endpoint, a sentinel position, or a valid element.
      constexpr bool advance( Skipfield step ) noexcept
      { // internal tool
        skipfield_ += step;
        element_ += step + *skipfield_;
        skipfield_ += *skipfield_;
        return !exhausted();
      }

      // Step the iterator to the next block.
      constexpr bool next() noexcept
      {
        if ( block_->next != nullptr ) {
          block_     = block_->next;
          element_   = block_->element + *block_->skipfield;
          skipfield_ = block_->skipfield + *block_->skipfield;
          return true;
        }
        return false;
      }

      // Get the mutable reference of the data.
      NEST_FORCEINLINE constexpr Tp& mut() const noexcept { return element_->data; }

      constexpr Iterator( Item element, Ramp skipfield, Chunk block ) noexcept
        : skipfield_ { skipfield }, element_ { element }, block_ { block }
      {}

      template<bool C>
      NEST_FORCEINLINE static constexpr Iterator from( Iterator<C> other ) noexcept
      { return { other.element_, other.skipfield_, other.block_ }; }

      NEST_FORCEINLINE static constexpr Iterator start_of( Chunk block ) noexcept
      { return { block->element + *block->skipfield, block->skipfield + *block->skipfield, block }; }
      NEST_FORCEINLINE static constexpr Iterator sentinel_of( Chunk block ) noexcept
      { // see `allocate`
        if constexpr ( std::is_class_v<Item> && !std::is_constructible_v<Item, Entry*> )
          return { block->element + block->capacity, block->skipfield + block->capacity, block };
        return { details::utils::pointer_cast<Item>( block->skipfield ),
                 block->skipfield + block->capacity,
                 block };
      }

    public:
      using iterator_category = std::bidirectional_iterator_tag;
      using value_type        = std::conditional_t<Const, const Tp, Tp>;
      using pointer           = value_type*;
      using reference         = value_type&;
      using difference_type   = std::allocator_traits<AreaAlloc>::difference_type;

      constexpr Iterator() = default;

      constexpr pointer operator->() const noexcept { return std::addressof( mut() ); }
      constexpr reference operator*() const noexcept { return mut(); }

      constexpr Iterator& operator++() noexcept
      {
        if ( !advance() ) [[likely]]
          next();
        return *this;
      }
      constexpr Iterator operator++( int ) noexcept
      {
        auto copy = *this;
        operator++();
        return copy;
      }

      constexpr Iterator& operator--() noexcept
      {
        assert( block_ != nullptr );
        const auto dist = static_cast<size_type>( skipfield_ - block_->skipfield );
        if ( dist != 0 ) [[likely]] {
          const auto jump = static_cast<size_type>( *( skipfield_ - 1 ) );
          if ( jump < dist ) [[likely]] {
            const auto step = static_cast<std::ptrdiff_t>( jump ) + 1;
            element_ -= step;
            skipfield_ -= step;
            return *this;
          }
        }

        block_                    = block_->prev;
        const auto prev_skipfield = block_->skipfield + block_->capacity - 1;
        element_                  = // also see `allocate`
          details::utils::pointer_cast<Item>(
            details::utils::pointer_cast<typename std::pointer_traits<Ramp>::template rebind<std::byte>>(
              block_->skipfield )
            - ( ( *prev_skipfield + 1 ) * sizeof( Entry ) ) );
        skipfield_ = prev_skipfield - *prev_skipfield;
        return *this;
      }
      constexpr Iterator operator--( int ) noexcept
      {
        auto copy = *this;
        operator--();
        return copy;
      }

      [[nodiscard]] friend constexpr bool operator==( const Iterator& a, const Iterator& b ) noexcept
      { return a.element_ == b.element_; }

      // to support conversion
      [[nodiscard]] NEST_FORCEINLINE constexpr operator Iterator<true>() const noexcept
        requires( !Const )
      { return { element_, skipfield_, block_ }; }

      [[nodiscard]] NEST_FORCEINLINE friend constexpr Iterator next( Iterator iter ) noexcept
      { return ++iter; }
      [[nodiscard]] NEST_FORCEINLINE friend constexpr Iterator prev( Iterator iter ) noexcept
      { return --iter; }

      [[nodiscard]] NEST_FORCEINLINE friend constexpr Iterator next( Iterator iter,
                                                                     difference_type dist ) noexcept
      {
        using std::advance;
        advance( iter, dist );
        return iter;
      }
      [[nodiscard]] friend constexpr Iterator prev( Iterator iter, difference_type dist ) noexcept
      {
        if ( dist == 0 ) [[unlikely]]
          return iter;

        if ( dist > 0 ) {
          if ( iter.block_->occupied < dist ) {
            auto block = iter.block_;
            do
              --dist;
            while ( ( --iter ).block_ == block );

            while ( true ) {
              block = block->prev;
              // detect the tail node of the linked list
              assert( block->next != nullptr );
              if ( block->occupied >= dist ) {
                assert( block->occupied > dist || block->prev->next != nullptr );
                iter = sentinel_of( block );
                --iter;
                break;
              } else
                dist -= block->occupied;
            }
          }
          return std::prev( iter, dist );
        } else {
          using std::next;
          return next( iter, -dist );
        }
      }
      friend constexpr void advance( Iterator& iter, auto dist ) noexcept
      {
        auto step = static_cast<difference_type>( dist );
        if ( step == 0 ) [[unlikely]]
          return;

        if ( step > 0 ) {
          if ( iter.block_->occupied < step ) {
            do
              --step;
            while ( iter.advance() );

            auto block = iter.block_;
            while ( true ) {
              block = block->next;
              assert( block != nullptr );
              if ( block->occupied >= step ) {
                iter = start_of( block );
                break;
              } else {
                assert( block->next != nullptr );
                step -= block->occupied;
              }
            }
          }
          return std::advance( iter, step );
        } else {
          using std::prev;
          iter = prev( iter, -step );
        }
      }

      [[nodiscard]] friend constexpr difference_type distance( Iterator first, Iterator last ) noexcept
      { // We assume that the location of `first` is always ahead of the `last`.
        if ( first.block_ == last.block_ )
          return std::distance( first, last );

        difference_type dist = 0;
        do
          ++dist; // step to the sentinel
        while ( first.advance() );
        first.next();

        if ( first.block_ != last.block_ ) {
          auto block = first.block_;
          do {
            dist += block->occupied;
            block = block->next;
            assert( block != nullptr );
          } while ( block != last.block_ );
          first = start_of( last.block_ );
        }

        return std::distance( first, last ) + dist;
      }
    };

    // An iterator used to traverse empty blocks.
    class Filler {
      friend Hive;

    protected:
      Item element_   = nullptr;
      Ramp skipfield_ = nullptr;
      Chunk block_    = nullptr;
      Skipfield rest_ = 0; // the rest length of this hole

      constexpr Filler( Item element, Ramp skipfield, Chunk block ) noexcept
        : element_ { element }, skipfield_ { skipfield }, block_ { block }
      {}

    public:
      NEST_FORCEINLINE static constexpr Filler from( Chunk blank ) noexcept
      {
        assert( blank->occupied == 0 );
        Filler cursor { blank->element, blank->skipfield, blank };
        cursor.rest_ = blank->capacity;
        return cursor;
      }

      template<typename... Args>
      NEST_FORCEINLINE constexpr void occupy( Alloc& alloc, Args&&... args ) const
        noexcept( std::is_nothrow_constructible_v<Tp, Args...> )
      {
        static_assert( std::is_constructible_v<Tp, Args...> );
        if ( std::is_constant_evaluated() )
          std::allocator_traits<Alloc>::construct( alloc,
                                                   std::to_address( element_ ),
                                                   std::in_place,
                                                   std::forward<Args>( args )... );
        else
          std::allocator_traits<Alloc>::construct( alloc,
                                                   details::utils::pointer_cast<Tp*>( element_ ),
                                                   std::forward<Args>( args )... );
        std::construct_at( std::to_address( skipfield_ ), 0 );
      }

      NEST_FORCEINLINE constexpr Skipfield rest() const noexcept { return rest_; }
      NEST_FORCEINLINE constexpr Skipfield offset() const noexcept
      { return static_cast<Skipfield>( skipfield_ - block_->skipfield ); }

      constexpr bool advance() noexcept
      {
        if ( --rest_ > 0 ) {
          ++element_;
          ++skipfield_;
          return true;
        }
        return false;
      }

      // Take `step` steps forward in the current hole.
      constexpr bool advance( Skipfield step ) noexcept
      {
        assert( step <= rest_ );
        rest_ -= step;
        if ( rest_ > 0 ) {
          element_ += step;
          skipfield_ += step;
          return true;
        }
        return false;
      }

      template<bool C>
      NEST_FORCEINLINE constexpr explicit operator Iterator<C>() const noexcept
      { return { element_, skipfield_, block_ }; }
    };

    // Iterator types for holes will consume the current hole during stepping (i.e. remove it).
    class Muncher : public Filler {
      friend Hive;

      Index index_;

      using Filler::Filler;

    public:
      constexpr Muncher() = default;

      NEST_FORCEINLINE static constexpr Muncher from( Chunk hollow ) noexcept
      {
        assert( hollow->occupied < hollow->capacity );
        Muncher cursor { hollow->element + hollow->first_hole,
                         hollow->skipfield + hollow->first_hole,
                         hollow };
        cursor.rest_  = *cursor.skipfield_;
        cursor.index_ = cursor.element_->index;
        cursor.element_ -= cursor.rest_ - 1;
        cursor.skipfield_ -= cursor.rest_ - 1;
        return cursor;
      }

      constexpr bool advance() noexcept
      {
        if ( --this->rest_ > 0 ) {
          ++this->element_;
          ++this->skipfield_;
          return true;
        }
        pop_hole( this->block_, index_.next );
        if ( index_.next != Index::npos ) {
          this->element_   = this->block_->element + index_.next;
          this->skipfield_ = this->block_->skipfield + index_.next;
          this->rest_      = *this->skipfield_;
          assert( this->rest_ > 0 );
          index_ = this->element_->index;
          this->element_ -= this->rest_ - 1;
          this->skipfield_ -= this->rest_ - 1;
          return true;
        }
        return false;
      }

      // Take `step` steps forward in the current hole.
      constexpr bool advance( Skipfield step ) noexcept
      {
        assert( step <= this->rest_ );
        this->rest_ -= step;
        if ( this->rest_ > 0 ) {
          this->element_   = this->element_ + step;
          this->skipfield_ = this->skipfield_ + step;
          return true;
        }
        pop_hole( this->block_, index_.next );
        if ( index_.next != Index::npos ) {
          this->element_   = this->block_->element + index_.next;
          this->skipfield_ = this->block_->skipfield + index_.next;
          this->rest_      = *this->skipfield_;
          assert( this->rest_ > 0 );
          index_ = this->element_->index;
          this->element_ -= this->rest_ - 1;
          this->skipfield_ -= this->rest_ - 1;
          return true;
        }
        return false;
      }
    };

  public:
    [[nodiscard]] static constexpr HiveLimits block_capacity_default_limits() noexcept
    { return { min_default_capacity(), max_default_capacity() }; }
    [[nodiscard]] static constexpr HiveLimits block_capacity_hard_limits() noexcept
    {
      return { 3,
               (std::min<size_type>)( ( std::numeric_limits<Skipfield>::max )(),
                                      std::allocator_traits<Alloc>::max_size( {} ) ) };
    }
    [[nodiscard]] static constexpr bool is_within_hard_limits( HiveLimits limits ) noexcept
    {
      constexpr auto hard_limit = block_capacity_hard_limits();
      return hard_limit.min <= limits.min && limits.min <= limits.max && limits.max <= hard_limit.max;
    }

    using value_type      = Tp;
    using allocator_type  = Alloc;
    using pointer         = std::allocator_traits<Alloc>::pointer;
    using const_pointer   = std::allocator_traits<Alloc>::const_pointer;
    using reference       = value_type&;
    using const_reference = const value_type&;
    using size_type       = std::allocator_traits<Alloc>::size_type;
    using difference_type = std::allocator_traits<Alloc>::difference_type;

    constexpr Hive( HiveLimits block_limits, const Alloc& alloc ) noexcept
      : AllocCell( alloc )
      , max_capacity_ { static_cast<Skipfield>( block_limits.max ) }
      , min_capacity_ { static_cast<Skipfield>( block_limits.min ) }
    { assert( min_capacity_ <= max_capacity_ ); }
    constexpr explicit Hive( const Alloc& alloc ) noexcept
      : Hive( HiveLimits( min_default_capacity(), max_default_capacity() ), alloc )
    {}

    Hive( size_type count, HiveLimits block_limits, const Alloc& alloc = Alloc() )
      : Hive( block_limits, alloc )
    {
      if ( count > 0 ) {
        AreaAlloc area_alloc { this->allocator() };
        auto [blanks, total_capacity] = reserve_for( area_alloc, count, block_limits );
        details::utils::attempt(
          [&] {
            do {
              const auto num_constructed = (std::min<size_type>)( count, blanks->capacity );
              if constexpr ( details::traits::AllocatorTriviallyConstructible<Alloc, Tp>
                             && (details::traits::AllocatorTriviallyDestructible<Alloc, Tp>
                                 || std::is_nothrow_default_constructible_v<Tp>))
                std::ranges::uninitialized_fill_n( std::to_address( blanks->element ),
                                                   num_constructed,
                                                   std::in_place );
              else {
                auto target = blanks->element;
                details::utils::attempt(
                  [&] {
                    Skipfield total_constructed = 0;
                    do {
                      if ( std::is_constant_evaluated() )
                        std::allocator_traits<Alloc>::construct( this->allocator(), target, std::in_place );
                      else
                        std::allocator_traits<Alloc>::construct(
                          this->allocator(),
                          details::utils::pointer_cast<Tp*>( target ) );
                      ++target;
                      ++total_constructed;
                    } while ( total_constructed < num_constructed );
                  },
                  [&, origin = target] {
                    if ( origin != target )
                      purge( std::to_address( origin ), std::to_address( target ) );
                  } );
              }
              std::memset( details::utils::pointer_cast<void*>( blanks->skipfield ),
                           0,
                           num_constructed * sizeof( Skipfield ) );
              count -= num_constructed;
              blanks->occupied = static_cast<Skipfield>( num_constructed );
              occupied_ += num_constructed;
              capacity_ += blanks->capacity;
              if ( num_constructed < blanks->capacity ) {
                build_hole( blanks, num_constructed, blanks->capacity - num_constructed );
                add_hollow( hollow_, blanks );
              }
              attach( head_, detach( blanks ) );
            } while ( count > 0 );
          },
          [&] {
            if ( blanks != nullptr )
              discard( area_alloc, blanks );
            if ( head_ != nullptr )
              eliminate( area_alloc, head_ );
            occupied_ = 0;
            capacity_ = 0;
          } );
      }
    }
    explicit Hive( size_type count, const Alloc& alloc = Alloc() )
      : Hive( count, HiveLimits( min_default_capacity(), max_default_capacity() ), alloc )
    {}

    Hive( size_type count, const Tp& value, HiveLimits block_limits, const Alloc& alloc = Alloc() )
      : Hive( block_limits, alloc )
    { insert( count, value ); }
    Hive( size_type count, const Tp& value, const Alloc& alloc = Alloc() )
      : Hive( count, value, HiveLimits( min_default_capacity(), max_default_capacity() ), alloc )
    {}

    template<std::input_iterator InputIter>
    Hive( InputIter first, InputIter last, HiveLimits block_limits, const Alloc& alloc = Alloc() )
      : Hive( block_limits, alloc )
    { insert( first, last ); }
    template<std::input_iterator InputIter>
    Hive( InputIter first, InputIter last, const Alloc& alloc = Alloc() )
      : Hive( first, last, HiveLimits( min_default_capacity(), max_default_capacity() ), alloc )
    {}

#ifdef __cpp_lib_containers_ranges
    template<std::ranges::input_range R>
      requires std::convertible_to<std::ranges::range_reference_t<R>, Tp>
    Hive( std::from_range_t, R&& rg, HiveLimits block_limits, const Alloc& alloc = Alloc() )
      : Hive( block_limits, alloc )
    { insert_range( std::forward<R>( rg ) ); }
    template<std::ranges::input_range R>
      requires std::convertible_to<std::ranges::range_reference_t<R>, Tp>
    Hive( std::from_range_t, R&& rg, const Alloc& alloc = Alloc() )
      : Hive( std::from_range,
              std::forward<R>( rg ),
              HiveLimits( min_default_capacity(), max_default_capacity() ),
              alloc )
    {}
#endif

    constexpr explicit Hive( HiveLimits block_limits ) : Hive( block_limits, Alloc() ) {}
    constexpr Hive() noexcept( noexcept( Alloc() ) ) : Hive( Alloc() ) {}

    Hive( const Hive& other, const std::type_identity_t<Alloc>& alloc ) : Hive( alloc )
    {
      min_capacity_ = other.min_capacity_;
      max_capacity_ = other.max_capacity_;
      if ( other.head_ != nullptr ) {
        AreaAlloc area_alloc { this->allocator() };
        auto [list, new_capacity] = rebuild_from( area_alloc,
                                                  other.cbegin(),
                                                  other.size(),
                                                  HiveLimits( min_capacity_, max_capacity_ ) );
        if ( list->occupied < list->capacity )
          add_hollow( hollow_, list );
        head_     = list;
        occupied_ = other.size();
        capacity_ = new_capacity;
      }
    }
    Hive( const Hive& other )
      : Hive( other,
              std::allocator_traits<Alloc>::select_on_container_copy_construction( other.allocator() ) )
    {}

    Hive( Hive&& rhs, const std::type_identity_t<Alloc>& alloc )
      noexcept( std::allocator_traits<Alloc>::is_always_equal::value )
      : Hive( alloc )
    {
      if ( std::allocator_traits<Alloc>::is_always_equal::value || this->allocator() == rhs.allocator() )
        interchange( rhs );
      else {
        min_capacity_ = rhs.min_capacity_;
        max_capacity_ = rhs.max_capacity_;
        if ( rhs.head_ != nullptr ) {
          assert( rhs.size() > 0 );
          AreaAlloc area_alloc { this->allocator() };
          auto [list, new_capacity] =
            rebuild_from( area_alloc, rhs.begin(), rhs.size(), HiveLimits( min_capacity_, max_capacity_ ) );
          if ( list->occupied < list->capacity )
            add_hollow( hollow_, list );
          head_     = list;
          occupied_ = rhs.size();
          capacity_ = new_capacity;
        }
      }
    }
    Hive( Hive&& rhs ) noexcept : AllocCell( std::move( rhs ) ) { interchange( rhs ); }

    Hive( std::initializer_list<Tp> ilist, const Alloc& alloc = Alloc() )
      : Hive( ilist.begin(), ilist.end(), alloc )
    {}
    Hive( std::initializer_list<Tp> ilist, HiveLimits block_limits, const Alloc& alloc = Alloc() )
      : Hive( ilist.begin(), ilist.end(), block_limits, alloc )
    {}

    ~Hive() noexcept
    {
      if ( capacity_ > 0 ) {
        AreaAlloc area_alloc { this->allocator() };
        if ( vacuum_ != nullptr )
          discard( area_alloc, vacuum_ );
        if ( head_ != nullptr )
          eliminate( area_alloc, head_ );
      }
    }

    Hive& operator=( const Hive& other )
    { // To satisfy the requirement in Cpp17CopyAssignable that `t = v` does not change `v`,
      // we need to handle self-assignment.
      if ( this == &other ) [[unlikely]]
        return *this;
      // The standard said "All elements in *this are either copy-assigned to, or destroyed."
      // And current-limits is unchanged.
      clear();
      if constexpr ( std::allocator_traits<Alloc>::propagate_on_container_copy_assignment::value
                     && !std::allocator_traits<Alloc>::is_always_equal::value ) {
        if ( vacuum_ != nullptr && this->allocator() != other.allocator() ) {
          AreaAlloc area_alloc { this->allocator() };
          capacity_ -= discard( area_alloc, vacuum_ );
        }
      }
      this->pocca( other.allocator() );
      fill_from( other.cbegin(), other.size() );
      return *this;
    }
    Hive& operator=( Hive&& rhs )
      noexcept( std::allocator_traits<Alloc>::is_always_equal::value
                || std::allocator_traits<Alloc>::propagate_on_container_move_assignment::value )
    {
      if ( this == &rhs ) [[unlikely]]
        return *this;
      clear();
      if constexpr ( std::allocator_traits<Alloc>::is_always_equal::value
                     || std::allocator_traits<Alloc>::propagate_on_container_move_assignment::value ) {
        if constexpr ( !std::allocator_traits<Alloc>::is_always_equal::value ) {
          if ( vacuum_ != nullptr && this->allocator() != rhs.allocator() ) {
            AreaAlloc area_alloc { this->allocator() };
            capacity_ -= discard( area_alloc, vacuum_ );
          }
        }
        this->pocma( std::move( rhs.allocator() ) );
        interchange( rhs );
      } else if ( this->allocator() == rhs.allocator() )
        interchange( rhs );
      else {
        fill_from( rhs.begin(), rhs.size() );
        rhs.clear();
      }
      return *this;
    }
    Hive& operator=( std::initializer_list<Tp> ilist )
    {
      assign( ilist );
      return *this;
    }

    void assign( size_type count, const Tp& value )
    {
      clear();
      insert( count, value );
    }
    template<std::input_iterator InputIt>
    void assign( InputIt first, InputIt last )
    {
      clear();
      insert( first, last );
    }
    void assign( std::initializer_list<Tp> ilist ) { assign( ilist.begin(), ilist.end() ); }

#ifdef __cpp_lib_containers_ranges
    template<std::ranges::input_range R>
      requires std::convertible_to<std::ranges::range_reference_t<R>, Tp>
    void assign_range( R&& rg )
    {
      clear();
      insert_range( std::forward<R>( rg ) );
    }
#endif

    using iterator               = Iterator<false>;
    using const_iterator         = Iterator<true>;
    using reverse_iterator       = std::reverse_iterator<iterator>;
    using const_reverse_iterator = std::reverse_iterator<const_iterator>;

    [[nodiscard]] const_iterator cbegin() const noexcept
    {
      if ( head_ == nullptr ) [[unlikely]]
        return {};
      return const_iterator::start_of( head_ );
    }
    [[nodiscard]] const_iterator begin() const noexcept { return cbegin(); }
    [[nodiscard]] iterator begin() noexcept { return iterator::from( cbegin() ); }

    [[nodiscard]] const_iterator cend() const noexcept
    {
      if ( head_ == nullptr ) [[unlikely]]
        return {};
      assert( head_->prev != nullptr );
      return const_iterator::sentinel_of( head_->prev );
    }
    [[nodiscard]] const_iterator end() const noexcept { return cend(); }
    [[nodiscard]] iterator end() noexcept { return iterator::from( cend() ); }

    [[nodiscard]] const_reverse_iterator crbegin() const noexcept
    { return std::make_reverse_iterator( cend() ); }
    [[nodiscard]] const_reverse_iterator rbegin() const noexcept
    { return std::make_reverse_iterator( cend() ); }
    [[nodiscard]] reverse_iterator rbegin() noexcept { return std::make_reverse_iterator( end() ); }

    [[nodiscard]] const_reverse_iterator crend() const noexcept
    { return std::make_reverse_iterator( cbegin() ); }
    [[nodiscard]] const_reverse_iterator rend() const noexcept
    { return std::make_reverse_iterator( cbegin() ); }
    [[nodiscard]] reverse_iterator rend() noexcept { return std::make_reverse_iterator( begin() ); }

    [[nodiscard]] const_iterator get_iterator( const_pointer obj ) const noexcept
    {
      assert( head_ != nullptr );
      assert( obj != nullptr );
      const auto addr = details::utils::pointer_cast<const std::byte*>( obj );
      auto block      = head_;
      while ( addr < details::utils::pointer_cast<const std::byte*>( block->element )
              || addr >= details::utils::pointer_cast<const std::byte*>( block->skipfield ) )
        // For the safety of the last comparison, please refer to the comments in `Iterator::exhaust`.
        block = block->next;
      assert( block != nullptr );
      const auto offset =
        ( addr - details::utils::pointer_cast<const std::byte*>( block->element ) ) / sizeof( Entry );
      return { block->element + offset, block->skipfield + offset, block };
    }
    [[nodiscard]] iterator get_iterator( const_pointer obj ) noexcept
    { return iterator::from( const_cast<const Hive*>( this )->get_iterator( obj ) ); }

    [[nodiscard]] bool empty() const noexcept { return occupied_ == 0; }
    [[nodiscard]] size_type size() const noexcept { return occupied_; }
    [[nodiscard]] size_type capacity() const noexcept { return capacity_; }
    [[nodiscard]] size_type max_size() const noexcept
    { return std::allocator_traits<Alloc>::max_size( this->allocator() ); }

    [[nodiscard]] HiveLimits block_capacity_limits() const noexcept
    { return { min_capacity_, max_capacity_ }; }

    template<typename... Args>
    iterator emplace( Args&&... args )
    {
      iterator result;
      if ( hollow_ != nullptr ) {
        auto hole = Muncher::from( hollow_ );
        hole.occupy( this->allocator(), std::forward<Args>( args )... );
        ++hole.block_->occupied;
        if ( hole.advance() )
          fix_hole( hole.skipfield_, hole.rest() );
        else {
          assert( hole.block_->occupied == hole.block_->capacity );
          remove_hollow( hollow_, hole.block_ );
        }
        result = static_cast<iterator>( hole );
      } else {
        // try to re-use the idle blocks.
        if ( vacuum_ != nullptr ) {
          result = fill_blank( vacuum_, std::forward<Args>( args )... );
          add_hollow( hollow_, vacuum_ );
          attach( head_, detach( vacuum_ ) );
        } else {
          // allocate one
          AreaAlloc area_alloc { this->allocator() };
          auto blank = allocate( area_alloc, next_capacity() );
          details::utils::attempt( [&] { result = fill_blank( blank, std::forward<Args>( args )... ); },
                                   [&] { deallocate( area_alloc, blank ); } );
          capacity_ += blank->capacity;
          add_hollow( hollow_, blank );
          attach( head_, blank );
        }
      }

      ++occupied_;
      return result;
    }
    template<typename... Args>
    NEST_FORCEINLINE iterator emplace_hint( const_iterator, Args&&... args )
    { return emplace( std::forward<Args>( args )... ); }

    NEST_FORCEINLINE iterator insert( const Tp& value ) { return emplace( value ); }
    NEST_FORCEINLINE iterator insert( Tp&& value ) { return emplace( std::move( value ) ); }

    NEST_FORCEINLINE iterator insert( const_iterator, const Tp& value ) { return emplace( value ); }
    NEST_FORCEINLINE iterator insert( const_iterator, Tp&& value ) { return emplace( std::move( value ) ); }

    template<std::input_iterator InputIter>
    NEST_FORCEINLINE void insert( InputIter first, InputIter last )
    {
      if ( first == last ) [[unlikely]]
        return;
      if constexpr ( std::forward_iterator<InputIter> )
        introduce( first, static_cast<size_type>( std::distance( first, last ) ) );
      else
        introduce( first, last );
    }

    NEST_FORCEINLINE void insert( std::initializer_list<Tp> ilist ) { insert( ilist.begin(), ilist.end() ); }
    NEST_FORCEINLINE void insert( size_type count, const Tp& value )
    {
      if ( count == 0 ) [[unlikely]]
        return;
      introduce( value, count );
    }

#ifdef __cpp_lib_containers_ranges
    template<std::ranges::input_range R>
      requires std::convertible_to<std::ranges::range_reference_t<R>, Tp>
    NEST_FORCEINLINE void insert_range( R&& rg )
    {
      if constexpr ( std::ranges::sized_range<std::remove_reference_t<R>> )
        introduce( std::ranges::begin( rg ), std::ranges::size( rg ) );
      else // To prevent the difference between the sentinel type and the iterator type.
        introduce( std::ranges::begin( rg ), std::ranges::end( rg ) );
    }
#endif

    iterator erase( const_iterator pos )
    {
      assert( occupied_ > 0 );
      assert( pos != cend() );
      const auto next = std::next( pos );
      const auto full = pos.block_->occupied == pos.block_->capacity;
      // Only one element will be deleted.
      // Manually write down the deletion logic to achieve the most simplified calculation.
      destroy( std::addressof( pos.mut() ) );
      --occupied_;
      --pos.block_->occupied;
      if ( pos.block_->occupied == 0 ) {
        assert( full == false );
        pos.block_->first_hole = Index::npos;
        const auto block       = pos.block_->next;
        remove_hollow( hollow_, pos.block_ );
        if ( pos.block_ != head_ ) {
          unlink( head_, pos.block_ );
          attach( vacuum_, pos.block_ );
        } else
          attach( vacuum_, detach( head_ ) );
        if ( block != nullptr )
          return iterator::from( next );
        return end();
      } else {
        add_hole( pos.block_, pos.offset(), 1 );
        if ( full )
          add_hollow( hollow_, pos.block_ );
      }
      return iterator::from( next );
    }
    iterator erase( const_iterator first, const_iterator last )
    {
      while ( first != last ) {
        if ( first.block_ != last.block_ ) {
          assert( first.block_->next != nullptr );
          const auto full = first.block_->occupied == first.block_->capacity;
          occupied_ -= remove( first );
          if ( first.block_->occupied == 0 ) {
            if ( !full )
              remove_hollow( hollow_, first.block_ );
            if ( first.block_ != head_ ) {
              auto block = first.block_;
              first      = const_iterator::start_of( first.block_->next );
              unlink( head_, block );
              attach( vacuum_, block );
            } else {
              first = const_iterator::start_of( head_->next );
              attach( vacuum_, detach( head_ ) );
              assert( head_ != nullptr ); // due to `last`
            }
          } else {
            if ( full )
              add_hollow( hollow_, first.block_ );
            first = const_iterator::start_of( first.block_->next );
          }
          continue;
        }

        const auto full = first.block_->occupied == first.block_->capacity;
        occupied_ -= remove( first, last );
        if ( first.block_->occupied == 0 ) {
          if ( !full )
            remove_hollow( hollow_, first.block_ );
          // Only the sentinel of the last block can be obtained through the `end` method.
          assert( last == cend() );
          assert( first.block_->next == nullptr );
          if ( first.block_ != head_ )
            unlink( head_, first.block_ );
          else
            detach( head_ );
          attach( vacuum_, first.block_ );
          return end();
        } else if ( full )
          add_hollow( hollow_, first.block_ );
        return iterator::from( last );
      }
      return iterator::from( first );
    }

    void reserve( size_type new_cap )
    {
      if ( new_cap <= capacity_ )
        return;
      throw_if_exceed( new_cap );
      new_cap -= capacity_;

      AreaAlloc area_alloc { this->allocator() };
      const auto [blanks, total_capacity] =
        reserve_for( area_alloc, new_cap, { min_capacity_, max_capacity_ } );
      concat( vacuum_, blanks );
      capacity_ += total_capacity;
    }

    void trim_capacity()
    {
      if ( vacuum_ == nullptr )
        return;
      AreaAlloc area_alloc { this->allocator() };
      capacity_ -= discard( area_alloc, vacuum_ );
    }
    void trim_capacity( size_type new_cap )
    { // NOTE: The standard requires complexity linear in the number of blocks deallocated.
      // This implementation follows the same strategy as plf::hive,
      // and may therefore scan the entire reserved chain.
      if ( new_cap >= capacity_ || vacuum_ == nullptr )
        return;
      auto redundant = capacity_ - new_cap;
      if ( redundant < min_capacity_ )
        return;

      AreaAlloc area_alloc { this->allocator() };
      for ( auto idle = vacuum_->next; idle != nullptr; ) {
        if ( idle->capacity > redundant ) {
          idle = idle->next;
          continue;
        }
        capacity_ -= idle->capacity;
        redundant -= idle->capacity;
        const auto next = idle->next;
        unlink( vacuum_, idle );
        deallocate( area_alloc, std::exchange( idle, next ) );
      }
      if ( vacuum_->capacity <= redundant ) {
        capacity_ -= vacuum_->capacity;
        deallocate( area_alloc, detach( vacuum_ ) );
      }
    }

    void shrink_to_fit()
    {
      if ( occupied_ == capacity_ )
        return;
      AreaAlloc area_alloc { this->allocator() };
      if ( vacuum_ != nullptr )
        capacity_ -= discard( area_alloc, vacuum_ );
      if ( occupied_ == capacity_ )
        return;

      assert( occupied_ > 0 );
      assert( head_ != nullptr );
      auto target = hollow_;
      if ( auto source = target != nullptr ? target->next_hollow : nullptr; source != nullptr ) {
        assert( head_->next != nullptr );
        auto hole      = Muncher::from( target );
        auto extractor = iterator::start_of( source );
        // There are at least 2 nodes on the chain.
        while ( true ) {
          transfer( hole, extractor );
          // In this point, there are only three possibilities:
          // * the hole is full,
          // * the extractor is exhausted,
          // * or we have reached the end of the hollow chain (In this case, both of the above
          //   situations can occur separately.).
          if ( extractor.exhausted() ) {
            // source is now empty, deallocate it
            const auto next_hollow = source->next_hollow;
            purge( iterator::start_of( source ) );
            remove_hollow( hollow_, source );
            if ( source != head_ )
              unlink( head_, source );
            else
              detach( head_ );
            capacity_ -= source->capacity;
            deallocate( area_alloc, std::exchange( source, next_hollow ) );
            if ( source != nullptr )
              extractor = iterator::start_of( source );
          } else {
            remove( const_iterator::start_of( source ), extractor );
            assert( source->occupied > 0 );
          }
          if ( target->occupied == target->capacity ) {
            // target is now full, let source be the new target
            remove_hollow( hollow_, target );
            target = source;
            if ( target != nullptr ) {
              source = source->next_hollow;
              if ( source == nullptr )
                break;
              hole      = Muncher::from( target );
              extractor = iterator::start_of( source );
            } else
              break;
          } else if ( source == nullptr )
            break;
        }
      }

      assert( target == nullptr || hollow_ == target );
      if ( target != nullptr && target->capacity > min_capacity_ ) {
        assert( target->next_hollow == nullptr );
        assert( target->occupied < target->capacity );
        const auto blank = allocate( area_alloc, (std::max)( target->occupied, min_capacity_ ) );
        auto hole        = Filler::from( blank );
        details::utils::attempt( [&] { transfer( hole, iterator::start_of( target ) ); },
                                 [&] {
                                   if ( blank->occupied > 0 )
                                     purge( std::to_address( blank->element ),
                                            std::to_address( blank->element ) + blank->occupied );
                                   deallocate( area_alloc, blank );
                                 } );
        hollow_ = ( blank->occupied < blank->capacity ) ? blank : nullptr;
        capacity_ -= target->capacity;
        capacity_ += blank->capacity;
        if ( target != head_ ) {
          unlink( head_, target );
          link( head_, blank );
        } else {
          detach( head_ );
          attach( head_, blank );
        }
        purge( iterator::start_of( target ) );
        deallocate( area_alloc, target );
      }
    }

    void reshape( HiveLimits block_limits )
    {
      if ( !is_within_hard_limits( block_limits ) )
#ifdef __cpp_exceptions
        throw std::invalid_argument( "supplied block limits does not satisfy the hard limits" );
#else
        std::terminate();
#endif

      if ( min_capacity_ >= block_limits.min && max_capacity_ <= block_limits.max ) {
        max_capacity_ = block_limits.max;
        min_capacity_ = block_limits.min;
        return;
      }

      AreaAlloc area_alloc { this->allocator() };
      if ( min_capacity_ > block_limits.max || max_capacity_ < block_limits.min ) {
        max_capacity_ = block_limits.max;
        min_capacity_ = block_limits.min;
        if ( vacuum_ != nullptr )
          capacity_ -= discard( area_alloc, vacuum_ );
        if ( occupied_ == 0 || capacity_ == 0 )
          return;
        assert( head_ != nullptr );
        auto [list, total_capacity] = rebuild_from( area_alloc, begin(), occupied_, block_limits );
        std::ranges::swap( head_, list );
        hollow_ = nullptr;
        if ( head_->occupied < head_->capacity )
          add_hollow( hollow_, head_ );
        capacity_ = total_capacity;
        eliminate( area_alloc, list );
        return;
      }

      // If an exception is thrown, the specified block limit will violate the current hive limit.
      // This is what is called an "unspecified result".
      max_capacity_ = block_limits.max;
      min_capacity_ = block_limits.min;
      if ( vacuum_ != nullptr )
        capacity_ -= discard_unfit( area_alloc, vacuum_, block_limits );
      if ( occupied_ == 0 || capacity_ == 0 )
        return;

      Chunk unfitness     = nullptr;
      size_type num_unfit = 0;
      // collect the blocks that does not satisfy the new limit
      for ( auto block = head_->next; block != nullptr; ) {
        if ( block->capacity >= min_capacity_ && block->capacity <= max_capacity_ ) {
          block = block->next;
          continue;
        }
        num_unfit += block->occupied;
        if ( block->occupied < block->capacity )
          remove_hollow( hollow_, block );
        const auto next = block->next;
        unlink( head_, block );
        attach( unfitness, block );
        block = next;
      }
      if ( head_->capacity < min_capacity_ || head_->capacity > max_capacity_ ) {
        num_unfit += head_->occupied;
        if ( head_->occupied < head_->capacity )
          remove_hollow( hollow_, head_ );
        attach( unfitness, detach( head_ ) );
      }
      if ( unfitness == nullptr )
        return;

      auto extractor = iterator::start_of( unfitness );
      details::utils::attempt(
        [&] {
          if ( head_ == nullptr ) {
            auto [list, new_capacity] = rebuild_from( area_alloc, extractor, num_unfit, block_limits );
            if ( list->occupied < list->capacity )
              add_hollow( hollow_, list );
            head_ = list;
            capacity_ += new_capacity;
            return;
          }

          if ( vacuum_ != nullptr ) {
            auto [list, num_transferred] = migrate( vacuum_, extractor );
            if ( num_transferred == num_unfit && list->occupied < list->capacity )
              add_hollow( hollow_, list );
            concat( head_, list );
            num_unfit -= num_transferred;
          }
          if ( !extractor.exhausted() ) {
            const auto [blanks, new_capacity] = reserve_for( area_alloc, num_unfit, block_limits );
            capacity_ += new_capacity;
            concat( vacuum_, blanks );

            auto [list, num_transferred] = migrate( vacuum_, extractor );
            assert( num_transferred == num_unfit );
            if ( list->occupied < list->capacity )
              add_hollow( hollow_, list );
            concat( head_, list );
          }
        },
        [&] {
          // Exception will only be thrown during `transfer_to`, the unfitness must be not null.
          assert( unfitness != nullptr );
          while ( unfitness != extractor.block_ ) {
            purge( iterator::start_of( unfitness ) );
            deallocate( area_alloc, detach( unfitness ) );
          }
          // Similarly, since the transfer process has not been completed,
          // it is certain that the unfitness has not been fully accessed.
          if ( extractor != iterator::start_of( unfitness ) )
            remove( const_iterator::start_of( unfitness ), extractor );

          do {
            if ( unfitness->occupied < unfitness->capacity )
              add_hollow( hollow_, unfitness );
            attach( head_, detach( unfitness ) );
          } while ( unfitness != nullptr );
        } );

      eliminate( area_alloc, unfitness );
    }

    void clear() noexcept
    {
      while ( head_ != nullptr ) {
        remove( head_ );
        head_->prev_hollow = head_->next_hollow = nullptr;
        attach( vacuum_, std::exchange( head_, head_->next ) );
      }
      occupied_ = 0;
      hollow_   = nullptr;
      assert( head_ == nullptr );
    }

    void splice( Hive& other )
    {
      if ( this == &other ) [[unlikely]] {
        assert( false ); // erronous behavior
        std::terminate();
      }
      assert( this->allocator() == other.allocator() ); // UB

      if ( other.size() == 0 )
        return;
      size_type transferred_cap = 0;
      BiList sparse { other.hollow_, other.hollow_ };
      for ( auto block = other.head_; block != nullptr; block = block->next ) {
        throw_if_violate( block->capacity, block->capacity );
        transferred_cap += block->capacity;
        if ( block->next_hollow == nullptr && block->occupied < block->capacity )
          sparse.tail = block;
      }

      if ( other.hollow_ != nullptr ) {
        if ( hollow_ != nullptr ) {
          sparse.tail->next_hollow = hollow_;
          hollow_->prev_hollow     = sparse.tail;
        }
        hollow_ = sparse.head;
      }
      concat( head_, other.head_ );
      occupied_ += other.occupied_;
      other.head_     = nullptr;
      other.hollow_   = nullptr;
      other.occupied_ = 0;
      other.capacity_ -= transferred_cap;
      capacity_ += transferred_cap;
    }
    void splice( Hive&& other ) { splice( other ); }

    template<typename Pred = std::equal_to<Tp>>
    size_type unique( Pred pred = Pred() )
    {
      if ( occupied_ < 2 )
        return 0;
      size_type total_repetition   = 0;
      size_type currently_repeated = 0;
      auto first                   = begin();
      auto cursor                  = std::next( first );
      while ( true ) {
        // block-based iteration
        const bool repetitive   = std::invoke( pred, *first, *cursor );
        // The most recently identified element, not the last-tail element.
        auto last               = cursor;
        const bool within_block = cursor.advance();
        currently_repeated += static_cast<size_type>( repetitive );
        if ( !repetitive || !within_block ) {
          if ( currently_repeated == 0 ) {
            assert( repetitive == false );
            if ( within_block || cursor.next() ) {
              first = last;
              continue;
            }
            break;
          }

          const auto no_more_block = !within_block && !cursor.next();
          if ( last.block_ == first.block_ ) {
            const auto full = first.block_->occupied == first.block_->capacity;
            const auto iter = std::next( first );
            if ( repetitive ) {
              assert( !within_block );
              // remove [first + 1, block_end)
              wipe( iter );
              add_suffix_hole( iter.block_,
                               iter.offset(),
                               static_cast<Skipfield>( iter.block_->capacity - iter.offset() ) );
            } else {
              // remove [first + 1, last)
              wipe( iter, last );
              add_suffix_hole( iter.block_, iter.offset(), last.offset() - iter.offset() );
              first = last;
            }
            if ( full )
              add_hollow( hollow_, first.block_ );
            assert( first.block_->occupied > 0 );
          } else if ( repetitive && !within_block ) {
            // remove the whole last.block_
            const auto last_full = last.block_->occupied == last.block_->capacity;
            remove( last.block_ );
            assert( last.block_->occupied == 0 );
            assert( last.block_ != head_ );
            if ( !last_full )
              remove_hollow( hollow_, last.block_ );
            unlink( head_, last.block_ );
            attach( vacuum_, last.block_ );
          } else {
            // remove the prefix of last.block_
            assert( repetitive == false );
            const auto last_full = last.block_->occupied == last.block_->capacity;
            remove( const_iterator::start_of( last.block_ ), last );
            assert( last.block_->occupied > 0 );
            if ( last_full )
              add_hollow( hollow_, last.block_ );
            first = last;
          }
          occupied_ -= currently_repeated;
          total_repetition += currently_repeated;
          if ( !within_block && no_more_block )
            break;
          currently_repeated = 0;
        }
      }
      return total_repetition;
    }

    template<typename Comp = std::less<Tp>>
    void sort( Comp comp = Comp() )
    {
      if ( occupied_ < 2 )
        return;
      if constexpr ( sizeof( Tp ) <= 2 * sizeof( void* )
                     && (std::is_trivially_copyable_v<Tp> || std::is_move_assignable_v<Tp>)) {
        // Since Tp is a sub-object of Entry,
        // the element pointed to by the free memory block must meet the alignment requirements of Tp;
        // and if there is such a free block with the size that meets our needs, we will reuse its memory.
        static_assert( alignof( Tp ) <= alignof( Entry ) );
        auto borrowed = borrow_from( vacuum_, occupied_ * sizeof( Tp ) );
        if ( borrowed != nullptr )
          direct_sort( details::utils::pointer_cast<Tp*>( borrowed->element ), std::move( comp ) );
        else {
          const auto allocated = std::allocator_traits<Alloc>::allocate( this->allocator(), occupied_ );
          details::utils::ensure(
            [&] { direct_sort( std::to_address( allocated ), std::move( comp ) ); },
            [&] { std::allocator_traits<Alloc>::deallocate( this->allocator(), allocated, occupied_ ); } );
        }
      } else {
        const auto dispatch_to = [&]<typename Ordinal>( std::type_identity<Ordinal> ) {
          using BufferLayout = details::utils::SoALayout<Tp*, Ordinal>;
          if constexpr ( BufferLayout::alignment <= alignof( Entry ) ) {
            auto borrowed =
              borrow_from( vacuum_,
                           BufferLayout::allocation( occupied_ ) * sizeof( BufferLayout::value_type ) );
            if ( borrowed != nullptr ) {
              indirect_sort(
                details::utils::pointer_cast<Tp**>( borrowed->element ),
                reinterpret_cast<Ordinal*>(
                  details::utils::pointer_cast<std::byte*>( borrowed->element )
                  + BufferLayout::split( occupied_,
                                         reinterpret_cast<std::uintptr_t>(
                                           details::utils::pointer_cast<void*>( borrowed->element ) ) )
                      .front() ),
                std::move( comp ) );
              return;
            }
          }
          if constexpr ( alignof( Tp* ) <= alignof( Entry ) && alignof( Ordinal ) <= alignof( Entry ) ) {
            auto addresses = borrow_from( vacuum_, occupied_ * sizeof( Tp* ) );
            auto mapping   = borrow_from( vacuum_, occupied_ * sizeof( Ordinal ) );
            if ( mapping != nullptr && mapping == addresses )
              mapping = borrow_from( mapping->next, occupied_ * sizeof( Ordinal ) );
            if ( addresses != nullptr && mapping != nullptr ) {
              indirect_sort( details::utils::pointer_cast<Tp**>( addresses->element ),
                             details::utils::pointer_cast<Ordinal*>( mapping->element ),
                             std::move( comp ) );
              return;
            }
          }
          using BufferAlloc = BufferLayout::template rebind_alloc<Alloc>;
          BufferAlloc buffer_alloc { this->allocator() };
          const auto allocated = BufferLayout::allocate( buffer_alloc, occupied_ );
          details::utils::ensure(
            [&] {
              indirect_sort( details::utils::pointer_cast<Tp**>( allocated ),
                             reinterpret_cast<Ordinal*>(
                               details::utils::pointer_cast<std::byte*>( allocated )
                               + BufferLayout::split( occupied_,
                                                      reinterpret_cast<std::uintptr_t>(
                                                        details::utils::pointer_cast<void*>( allocated ) ) )
                                   .front() ),
                             std::move( comp ) );
            },
            [&] { BufferLayout::deallocate( buffer_alloc, allocated, occupied_ ); } );
        };

        const unsigned bits = std::bit_width( occupied_ - 1 );
        if ( bits <= 8 )
          return dispatch_to( std::type_identity<std::uint8_t>() );
        else if ( bits <= 16 )
          return dispatch_to( std::type_identity<std::uint16_t>() );
        else if ( bits <= 32 )
          return dispatch_to( std::type_identity<std::uint32_t>() );
        else if ( bits <= 64 )
          return dispatch_to( std::type_identity<std::uint64_t>() );
        else [[unlikely]]
          // Under normal circumstances, this branch will never be hit;
          // it's written here for some compatibility considerations,
          // since the standard doesn't explicitly state that an allocator's size_type must be a scalar type.
          return dispatch_to( std::type_identity<size_type>() );
      }
    }

    void swap( Hive& other )
      noexcept( std::allocator_traits<allocator_type>::propagate_on_container_swap::value
                || std::allocator_traits<allocator_type>::is_always_equal::value )
    {
      this->pocs( other.allocator() );
      interchange( other );
    }
    friend void swap( Hive& a, Hive& b ) noexcept( noexcept( a.swap( b ) ) ) { a.swap( b ); }

    // Please pay attention to the ODR-use issue when defining the macro NEST_DEBUG.
#ifdef NEST_DEBUG
    /// @brief This method is intended SOLELY for DEBUG purposes and SHOULD NOT APPEAR IN NORMAL CODE.
    ///        Element format: `["string"]` (has data) or `{count;prev.next}` (just hole)
    ///        Skip format:    `[0;length]` (repeated), `0`, `1` (separately)
    ///                        or `{length;...;length}` (just hole)
    template<typename OutputIter>
    [[nodiscard]] OutputIter _dump_to( OutputIter oiter ) const
    { // DEBUG ONLY
      if ( head_ == nullptr )
        return std::format_to( oiter, "<empty> (capacity={})", capacity_ );

      oiter        = std::format_to( oiter, "Hive (capacity={}, occupied={}):\n", capacity_, occupied_ );
      size_type id = 0;
      auto block   = head_;
      while ( true ) {
        oiter = std::format_to( oiter,
                                "- Block #{}   [capacity={}, occupied={}",
                                id++,
                                block->capacity,
                                block->occupied );
        if ( block->first_hole != Index::npos )
          oiter = std::format_to( oiter, ", first_hole={}]", block->first_hole );
        else
          *( oiter++ ) = ']';

        oiter          = std::ranges::copy( "\n    Element: ", oiter ).out;
        auto element   = block->element;
        auto skipfield = block->skipfield;
        while ( true ) {
          if ( *skipfield > 0 ) {
            element += *skipfield - 1;
            const auto index = element->index;
            oiter            = std::format_to( oiter, "{{{};", *skipfield );
            if ( index.prev == index.next ) {
              assert( index.prev == Index::npos );
              oiter = std::ranges::copy( "#.#", oiter ).out;
            } else if ( index.prev == Index::npos )
              oiter = std::format_to( oiter, "#.{}", index.next );
            else if ( index.next == Index::npos )
              oiter = std::format_to( oiter, "{}.#", index.prev );
            else
              oiter = std::format_to( oiter, "{}.{}", index.prev, index.next );
            *( oiter++ ) = '}';
            ++element;
            skipfield += *skipfield;
          } else {
            oiter = std::format_to( oiter, "[{}]", element->data );
            ++element;
            ++skipfield;
          }
          if ( details::utils::pointer_cast<const void*>( element )
               < details::utils::pointer_cast<const void*>( block->skipfield ) )
            oiter = std::ranges::copy( ", ", oiter ).out;
          else
            break;
        }

        oiter                     = std::ranges::copy( "\n    Skip:    ", oiter ).out;
        skipfield                 = block->skipfield;
        Skipfield continuous_zero = 0;
        while ( true ) {
          if ( *skipfield > 0 ) {
            if ( continuous_zero > 1 )
              oiter = std::format_to( oiter, "[0;{}], ", continuous_zero );
            else if ( continuous_zero > 0 )
              oiter = std::ranges::copy( "0, ", oiter ).out;
            continuous_zero = 0;
            if ( *skipfield > 1 )
              oiter = std::format_to( oiter, "{{{};...;{}}}", *skipfield, *( skipfield + *skipfield - 1 ) );
            else
              *( oiter++ ) = '1';
            skipfield += *skipfield;
          } else {
            ++skipfield;
            ++continuous_zero;
          }
          if ( skipfield < block->skipfield + block->capacity ) {
            if ( continuous_zero == 0 )
              oiter = std::ranges::copy( ", ", oiter ).out;
          } else {
            if ( continuous_zero > 1 )
              oiter = std::format_to( oiter, "[0;{}]", continuous_zero );
            else if ( continuous_zero > 0 )
              *( oiter++ ) = '0';
            break;
          }
        }

        block = block->next;
        if ( block != nullptr )
          *( oiter++ ) = '\n';
        else
          break;
      }
      return oiter;
    }
    [[nodiscard]] std::string _dump() const
    {
      std::string buffer;
      (void)_dump_to( std::back_inserter( buffer ) );
      return buffer;
    }
#endif

  private:
    template<typename... Args>
    static constexpr auto _trivially_constructible_v =
      details::traits::AllocatorTriviallyConstructible<Alloc, Tp, Args...>
      && ( (details::traits::AllocatorTriviallyDestructible<Alloc, Tp>
            && std::is_trivially_destructible_v<Tp>)
           || std::is_trivially_copyable_v<Tp> || std::is_nothrow_constructible_v<Tp, Args...> );
    static constexpr auto _trivially_destructible =
      details::traits::AllocatorTriviallyDestructible<Alloc, Tp> && std::is_trivially_destructible_v<Tp>;

    // member variables:

    // `head_` is a bidirectional linked list.
    Chunk head_             = nullptr;
    // `vacuum_` is a bidirectional linked list.
    Chunk vacuum_           = nullptr;
    // `hollow_` is a special bidirectional linked list.
    Chunk hollow_           = nullptr;
    size_type occupied_     = 0;
    size_type capacity_     = 0;
    Skipfield max_capacity_ = max_default_capacity();
    Skipfield min_capacity_ = min_default_capacity();

    NEST_FORCEINLINE constexpr Skipfield next_capacity() const noexcept
    { // accept size_type to prevent overflow
      return static_cast<Skipfield>( std::clamp<size_type>( occupied_, min_capacity_, max_capacity_ ) );
    }

    NEST_FORCEINLINE constexpr void throw_if_violate( Skipfield min_cap, Skipfield max_cap ) const
    {
      if ( min_cap > max_capacity_ || max_cap < min_capacity_ ) [[unlikely]]
#ifdef __cpp_exceptions
        throw std::length_error( "the source's active block limits does not satisfy the current limits" );
#else
        std::terminate();
      (void)min_cap;
      (void)max_cap;
#endif
    }
    NEST_FORCEINLINE constexpr void throw_if_exceed( size_type expected ) const
    {
      if ( expected > max_size() ) [[unlikely]]
#ifdef __cpp_exceptions
        throw std::length_error( "new size would exceed max_size()" );
#else
        std::terminate();
      (void)expected;
#endif
    }

    // Append a block from to the front of `list`, this function will not change the hollow pointer.
    NEST_FORCEINLINE static constexpr void attach( Chunk& list, Chunk block ) noexcept
    {
      assert( block != nullptr );
      if ( list != nullptr ) {
        block->prev = list->prev;
        block->next = list;
        list->prev  = block;
      } else {
        block->prev = block;
        block->next = nullptr;
      }
      list = block;
    }
    // Take a block from the head of list, this function will not change the hollow pointer.
    NEST_FORCEINLINE static constexpr Chunk detach( Chunk& list ) noexcept
    {
      assert( list != nullptr );
      auto block = list;
      list       = list->next;
      if ( list != nullptr )
        list->prev = block->prev;
      block->prev = block->next = nullptr;
      return block;
    }

    // Append a block from to the front of `list`, the list cannot be empty.
    NEST_FORCEINLINE static constexpr void link( Chunk& list, Chunk block ) noexcept
    {
      assert( list != nullptr );
      assert( block != nullptr );
      block->next = list;
      block->prev = list->prev;
      list->prev  = block;
      list        = block;
    }
    // Remove a specified block from its list, the block cannot be the head node of the list.
    // This function will not change the hollow pointer.
    NEST_FORCEINLINE static constexpr void unlink( Chunk& list, Chunk& block ) noexcept
    {
      assert( list != block );
      assert( block != nullptr );
      assert( block->prev != nullptr );
      block->prev->next = block->next;
      if ( block->next != nullptr )
        block->next->prev = block->prev;
      else {
        assert( list->prev == block );
        list->prev = block->prev;
      }
      block->prev = block->next = nullptr;
    }

    // Append the linked list `[front, tail]` to the front of `other`,
    // this function will not change the hollow pointer.
    NEST_FORCEINLINE static constexpr void concat( Chunk& list, Chunk other ) noexcept
    {
      assert( other != nullptr );
      assert( other->prev != nullptr );
      if ( list != nullptr ) {
        list->prev->next = other;
        std::ranges::swap( list->prev, other->prev );
      } else
        list = other;
    }

    // Add a newly hollow block into the hollow linked list.
    NEST_FORCEINLINE static constexpr void add_hollow( Chunk& hollow, Chunk& block ) noexcept
    {
      assert( block != nullptr );
      assert( block->occupied < block->capacity );
      assert( block->occupied > 0 );
      assert( block->prev_hollow == nullptr );
      assert( block->next_hollow == nullptr );
      assert( hollow != block );
      if ( hollow != nullptr ) {
        // push front
        hollow->prev_hollow = block;
        block->next_hollow  = hollow;
        hollow              = block;
      } else
        hollow = block;
    }
    // Remove the hollow relation from the list.
    NEST_FORCEINLINE static constexpr void remove_hollow( Chunk& hollow, Chunk& block ) noexcept
    {
      assert( hollow != nullptr );
      assert( block != nullptr );
      // `reshape` will strip an unprocessed block,
      // so it cannot be asserted that a block must be empty or full
      if ( block->prev_hollow != nullptr )
        block->prev_hollow->next_hollow = block->next_hollow;
      else {
        assert( hollow == block );
        hollow = block->next_hollow;
      }
      if ( block->next_hollow != nullptr )
        block->next_hollow->prev_hollow = block->prev_hollow;
      block->prev_hollow = block->next_hollow = nullptr;
    }

    /// @brief Find a block meet the specified `expected` number of bytes.
    /// @param expected The expected size, in bytes.
    NEST_FORCEINLINE static constexpr Chunk borrow_from( Chunk list, size_type expected ) noexcept
    {
      for ( ; list != nullptr; list = list->next ) {
        // Since the padding between element and skipfield is always 0,
        // the length of the usable bytes can be calculated directly in this way.
        if ( ( sizeof( Entry ) + sizeof( Skipfield ) ) * list->capacity >= expected )
          // we don't borrow the last dummy skipfield
          return list;
      }
      return nullptr;
    }

    // Pop the first hole.
    NEST_FORCEINLINE static constexpr void pop_hole( Chunk block, Skipfield next_hole ) noexcept
    {
      assert( block->first_hole != Index::npos );
      block->first_hole = next_hole;
      if ( next_hole != Index::npos )
        ( block->element + next_hole )->index.prev = Index::npos;
    }
    NEST_FORCEINLINE static constexpr void remove_hole( Chunk block, Index index ) noexcept
    {
      assert( block->first_hole != Index::npos );
      if ( index.prev != Index::npos )
        ( block->element + index.prev )->index.next = index.next;
      else
        block->first_hole = index.next;
      if ( index.next != Index::npos )
        ( block->element + index.next )->index.prev = index.prev;
    }

    /// @brief Fix the length information of the hole
    /// @param length The new length.
    NEST_FORCEINLINE static constexpr void fix_hole( Ramp first, Skipfield length ) noexcept
    {
      std::construct_at( std::to_address( first ), length );
      *( first + length - 1 ) = length;
    }
    /// @brief Create a hole in the block.
    /// @param pos The position of the first element.
    NEST_FORCEINLINE static constexpr void build_hole( Chunk block, Skipfield pos, Skipfield length ) noexcept
    {
      assert( pos + length - 1 != Index::npos );
      assert( block->first_hole == Index::npos );
      const auto origin = std::to_address( block->skipfield ) + pos;
      std::construct_at( origin, length );
      std::construct_at( origin + length - 1, length );
      // The index is only present in the last element.
      std::construct_at( std::to_address( block->element ) + pos + length - 1,
                         Index { Index::npos, Index::npos } );
      block->first_hole = pos + length - 1;
    }
    /// @brief Add a new hole to the block.
    /// @param pos The position of the first element.
    NEST_FORCEINLINE static constexpr void add_hole( Chunk block, Skipfield pos, Skipfield length ) noexcept
    {
      assert( pos + length - 1 != Index::npos );
      if ( block->first_hole != Index::npos ) {
        // Pointers that are out of range but will not be dereferenced are safe.
        const auto prev_neighbor = pos > 0 ? block->skipfield + pos - 1 : nullptr;
        // Note that allocate allocates an extra element at the end of the Skipfield array,
        // so dereferencing this pointer is always safe.
        const auto next_neighbor = block->skipfield + pos + length;
        if ( pos > 0 && *prev_neighbor > 0 && *next_neighbor > 0 ) {
          // merge both
          *( prev_neighbor - *prev_neighbor + 1 ) = *( next_neighbor + *next_neighbor - 1 ) =
            *prev_neighbor + *next_neighbor + length;
          // erase left
          remove_hole( block, ( block->element + pos - 1 )->index );
        } else if ( pos > 0 && *prev_neighbor > 0 ) {
          // merge left
          *( prev_neighbor - *prev_neighbor + 1 ) = *( block->skipfield + pos + length - 1 ) =
            *prev_neighbor + length;
          // update left
          const auto index = ( block->element + pos - 1 )->index;
          std::construct_at( std::to_address( block->element ) + pos + length - 1, index );
          if ( index.prev != Index::npos )
            ( block->element + index.prev )->index.next = pos + length - 1;
          else {
            assert( block->first_hole == pos - 1 );
            block->first_hole = pos + length - 1;
          }
          if ( index.next != Index::npos )
            ( block->element + index.next )->index.prev = pos + length - 1;
        } else if ( *next_neighbor > 0 )
          // merge right
          *( block->skipfield + pos ) = *( next_neighbor + *next_neighbor - 1 ) = *next_neighbor + length;
        else {
          // create a new hole
          *( block->skipfield + pos ) = *( block->skipfield + pos + length - 1 ) = length;
          std::construct_at( std::to_address( block->element ) + pos + length - 1,
                             Index { Index::npos, block->first_hole } );
          block->first_hole = ( block->element + block->first_hole )->index.prev = pos + length - 1;
        }
      } else
        build_hole( block, pos, length );
    }
    /// @brief Add a new hole that does not have any backward holes.
    NEST_FORCEINLINE static constexpr void add_suffix_hole( Chunk block,
                                                            Skipfield pos,
                                                            Skipfield length ) noexcept
    {
      assert( pos + length - 1 != Index::npos );
      if ( block->first_hole != Index::npos ) {
        const auto prev_neighbor = pos > 0 ? block->skipfield + pos - 1 : nullptr;
        if ( pos > 0 && *prev_neighbor > 0 ) {
          // merge left
          *( prev_neighbor - *prev_neighbor + 1 ) = *( block->skipfield + pos + length - 1 ) =
            *prev_neighbor + length;
          // update left
          const auto index = ( block->element + pos - 1 )->index;
          std::construct_at( std::to_address( block->element ) + pos + length - 1, index );
          if ( index.prev != Index::npos )
            ( block->element + index.prev )->index.next = pos + length - 1;
          else {
            assert( block->first_hole == pos - 1 );
            block->first_hole = pos + length - 1;
          }
          if ( index.next != Index::npos )
            ( block->element + index.next )->index.prev = pos + length - 1;
        } else {
          // create a new hole
          *( block->skipfield + pos ) = *( block->skipfield + pos + length - 1 ) = length;
          std::construct_at( std::to_address( block->element ) + pos + length - 1,
                             Index { Index::npos, block->first_hole } );
          block->first_hole = ( block->element + block->first_hole )->index.prev = pos + length - 1;
        }
      } else
        build_hole( block, pos, length );
    }
    /// @brief Add a new hole that does not have any forward holes.
    NEST_FORCEINLINE static constexpr void add_prefix_hole( Chunk block,
                                                            Skipfield pos,
                                                            Skipfield length ) noexcept
    {
      assert( pos + length - 1 != Index::npos );
      if ( block->first_hole != Index::npos ) {
        const auto next_neighbor = block->skipfield + pos + length;
        if ( *next_neighbor > 0 )
          // merge right
          *( block->skipfield + pos ) = *( next_neighbor + *next_neighbor - 1 ) = *next_neighbor + length;
        else {
          // create a new hole
          *( block->skipfield + pos ) = *( block->skipfield + pos + length - 1 ) = length;
          std::construct_at( std::to_address( block->element ) + pos + length - 1,
                             Index { Index::npos, block->first_hole } );
          block->first_hole = ( block->element + block->first_hole )->index.prev = pos + length - 1;
        }
      } else
        build_hole( block, pos, length );
    }

    static Chunk allocate( AreaAlloc& area_alloc, size_type cap )
    {
      const typename Layout::scheme_type scheme { 1, cap, cap + 1u };
      auto chunk = Layout::allocate( area_alloc, scheme );
      const auto [element_offset, skipfield_offset] =
        Layout::split( scheme,
                       reinterpret_cast<std::uintptr_t>( details::utils::pointer_cast<void*>( chunk ) ) );
      // Since the Entry contains a Index type aligned with the Skipfield,
      // padding is always zero under any circumstances.
      assert( skipfield_offset == element_offset + cap * sizeof( Entry ) );
      // We expect all fancy pointer constructions to be noexcept, so no exception protection is provided.
      std::allocator_traits<AreaAlloc>::construct( area_alloc,
                                                   details::utils::pointer_cast<Block*>( chunk ) );
      const auto block = details::utils::launder_as<Block>( chunk );
      // clang-format off
      // The standard library is quite weak when it comes to handling type conversions involving fancy pointers.

      // Specifically, for performance reasons, we adopted a SoA (Structure of Arrays) layout,
      // allocating Entry and Skipfield together.
      // This structure requires us to first allocate a full array aligned to the maximum alignment of Tp and Skipfield,
      // then split the memory block at appropriate offsets to obtain the starting address of the target arrays.

      // However, if the pointer returned by the allocator is not a plain pointer type,
      // pointer type conversion issues arise during the memory block splitting process.
      // In such cases, the only viable way to perform the pointer conversion is via the pointer_traits::pointer_to function,
      // which expects a reference to Tp (Tp&) rather than a pointer to Tp (Tp*).

      // According to the object lifetime rules, we cannot dereference this pointer without an existing valid Tp object.
      // However, since Entry's default constructor initializes the trivial Index object as the active member,
      // and the union destructor does nothing, we can actually directly default-construct an Entry object,
      // making the above type conversion operation valid; the same applies to Skipfield.

      // This approach satisfies the requirements for pointer dereferencing, and furthermore,
      // if different allocation strategies are employed at compile time (no longer following the SoA layout),
      // we can additionally make all container methods except get_iterator constexpr-compliant—allowing them to execute at compile time.
      // clang-format on
      if constexpr ( std::is_class_v<Item> )
        // Since mainstream fancy pointer implementations allow construction from raw pointers,
        // we can leverage this property to eliminate unnecessary construction steps in most cases.
        std::allocator_traits<AreaAlloc>::construct(
          area_alloc,
          reinterpret_cast<Entry*>( reinterpret_cast<std::byte*>( block ) + element_offset ) );
      if constexpr ( std::is_class_v<Ramp> )
        std::allocator_traits<AreaAlloc>::construct(
          area_alloc,
          reinterpret_cast<Skipfield*>( reinterpret_cast<std::byte*>( block ) + skipfield_offset ) );

      block->element = details::utils::pointer_cast<Item>(
        details::utils::pointer_cast<typename std::pointer_traits<Item>::template rebind<std::byte>>( chunk )
        + element_offset );
      block->skipfield = details::utils::pointer_cast<Ramp>(
        details::utils::pointer_cast<typename std::pointer_traits<Ramp>::template rebind<std::byte>>( chunk )
        + skipfield_offset );
      // We want to always increment element_ unconditionally when the Iterator is incremented,
      // and then check for out-of-bounds,
      // which saves one conditional branch compared to the normal approach.
      // To support this operation without causing undefined behavior,
      // we must allocate an additional dummy element at the end of the skipfield array.
      std::allocator_traits<AreaAlloc>::construct( area_alloc, std::to_address( block->skipfield ) + cap, 0 );
      block->capacity = static_cast<Skipfield>( cap );
      return details::utils::pointer_cast<Chunk>( std::move( block ) );
    }
    static void deallocate( AreaAlloc& area_alloc, Chunk block ) noexcept
    {
      const auto capacity = block->capacity;
      std::allocator_traits<AreaAlloc>::destroy( area_alloc, details::utils::pointer_cast<Block*>( block ) );
      Layout::deallocate( area_alloc, block, { 1, capacity, capacity + 1u } );
    }

    // Discard all the blocks in the idle list.
    static constexpr size_type discard( AreaAlloc& area_alloc, Chunk& idle ) noexcept
    {
      assert( idle != nullptr );
      size_type discarded_cap = 0;
      do {
        assert( idle->occupied == 0 );
        discarded_cap += idle->capacity;
        deallocate( area_alloc, std::exchange( idle, idle->next ) );
      } while ( idle != nullptr );
      assert( idle == nullptr );
      return discarded_cap;
    }
    // Discard the blocks in the idle list that do not meet the limits restrictions.
    static constexpr size_type discard_unfit( AreaAlloc& area_alloc, Chunk& idle, HiveLimits limits ) noexcept
    {
      assert( idle != nullptr );
      size_type discarded_cap = 0;

      for ( auto current = idle->next; current != nullptr; ) {
        if ( current->capacity < limits.min || current->capacity > limits.max ) {
          const auto next = current->next;
          unlink( idle, current );
          discarded_cap += current->capacity;
          deallocate( area_alloc, std::exchange( current, next ) );
        } else
          current = current->next;
      }
      if ( idle->capacity < limits.min || idle->capacity > limits.max ) {
        discarded_cap += idle->capacity;
        deallocate( area_alloc, detach( idle ) );
      }
      return discarded_cap;
    }

    /// @return (List, real_capacity)
    static constexpr std::pair<Chunk, size_type> reserve_for( AreaAlloc& area_alloc,
                                                              size_type capacity,
                                                              HiveLimits limits )
    {
      assert( capacity > 0 );
      const auto min_quantity = 1 + ( capacity - 1 ) / limits.max;
      assert( min_quantity > 0 );
      const auto average_cap = capacity / min_quantity;
      assert( average_cap <= limits.max );

      Chunk list = nullptr;
      if ( average_cap < limits.min ) {
        attach( list, allocate( area_alloc, limits.min ) );
        details::utils::attempt(
          [&] {
            for ( size_type i = 1; i < min_quantity; ++i )
              link( list, allocate( area_alloc, limits.min ) );
          },
          [&] { discard( area_alloc, list ); } );
        return { list, min_quantity * limits.min };
      }

      const auto num_large  = capacity % min_quantity;
      const auto num_normal = min_quantity - num_large;

      details::utils::attempt(
        [&] {
          if ( num_large > 0 ) {
            attach( list, allocate( area_alloc, average_cap + 1 ) );
            for ( size_type i = 1; i < num_large; ++i )
              link( list, allocate( area_alloc, average_cap + 1 ) );
          }
          if ( num_normal > 0 ) {
            if ( list == nullptr )
              attach( list, allocate( area_alloc, average_cap ) );
            else
              link( list, allocate( area_alloc, average_cap ) );
            for ( size_type i = 1; i < num_normal; ++i )
              link( list, allocate( area_alloc, average_cap ) );
          }
        },
        [&] {
          if ( list != nullptr )
            discard( area_alloc, list );
        } );
      return { list, num_normal * average_cap + num_large * ( average_cap + 1 ) };
    }

    template<typename... Args>
    NEST_FORCEINLINE constexpr void construct( Entry* location, Args&&... args )
      noexcept( std::is_nothrow_constructible_v<Tp, Args...> )
    {
      if ( std::is_constant_evaluated() )
        std::allocator_traits<Alloc>::construct( this->allocator(),
                                                 location,
                                                 std::in_place,
                                                 std::forward<Args>( args )... );
      else
        std::allocator_traits<Alloc>::construct( this->allocator(),
                                                 details::utils::pointer_cast<Tp*>( location ),
                                                 std::forward<Args>( args )... );
    }
    template<typename... Args>
    NEST_FORCEINLINE constexpr void construct( Tp* location, Args&&... args )
      noexcept( std::is_nothrow_constructible_v<Tp, Args...> )
    { std::allocator_traits<Alloc>::construct( this->allocator(), location, std::forward<Args>( args )... ); }

    NEST_FORCEINLINE constexpr void destroy( Tp* element ) noexcept
    {
      if constexpr ( !_trivially_destructible )
        std::allocator_traits<Alloc>::destroy( this->allocator(), element );
    }

    // Destroy the valid elements within a continuous range.
    NEST_FORCEINLINE constexpr void purge( Entry* first, Entry* last ) noexcept
    {
      assert( first < last );
      if constexpr ( !_trivially_destructible )
        do
          destroy( std::addressof( ( first++ )->data ) );
        while ( first != last );
    }
    NEST_FORCEINLINE constexpr void purge( Tp* first, const Tp* last ) noexcept
    {
      assert( first < last );
      if constexpr ( !_trivially_destructible )
        do
          destroy( first++ );
        while ( first != last );
    }

    // Destroy all elements on the block starting from iter itself.
    // This function does nothing but destroy elements.
    NEST_FORCEINLINE constexpr Skipfield purge( iterator iter ) noexcept
    {
      assert( iter != iterator() );
      assert( iter.exhausted() == false );
      assert( iter.block_->occupied <= iter.block_->capacity );
      if ( iter.element_ == iter.block_->element && iter.block_->occupied == iter.block_->capacity ) {
        purge( std::to_address( iter.block_->element ),
               std::to_address( iter.block_->element ) + iter.block_->occupied );
        return iter.block_->occupied;
      }
      Skipfield num_dropped = 0;
      do {
        if constexpr ( !_trivially_destructible )
          std::allocator_traits<Alloc>::destroy( this->allocator(), std::addressof( *iter ) );
        ++num_dropped;
      } while ( iter.advance() );
      return num_dropped;
    }
    NEST_FORCEINLINE constexpr Skipfield purge( iterator first, iterator last ) noexcept
    {
      assert( first != last );
      assert( last.exhausted() == false );
      Skipfield num_dropped = 0;
      do {
        if constexpr ( !_trivially_destructible )
          std::allocator_traits<Alloc>::destroy( this->allocator(), std::addressof( *first ) );
        ++num_dropped;
      } while ( ++first != last );
      return num_dropped;
    }

    // Destroy all elements on the block starting from `first` itself.
    // This function will remove the hole when iterating, but will not recover the hole info.
    constexpr Skipfield wipe( const_iterator first ) noexcept
    {
      assert( first != const_iterator() );
      assert( first.exhausted() == false );
      destroy( std::addressof( first.mut() ) );
      Skipfield num_deleted = 1;
      // Manually advance the iteration, so that there will be one less skipfield read operation.
      // In fact, it can be implemented as "advance + peek previous skipfield".
      for ( auto iter = first;; ) {
        if ( *( ++iter.skipfield_ ) > 0 ) {
          iter.element_ += *iter.skipfield_;
          remove_hole( iter.block_, iter.element_->index );
          iter.skipfield_ += *iter.skipfield_;
        }
        ++iter.element_;
        if ( iter.exhausted() )
          break;
        destroy( std::addressof( iter.mut() ) );
        ++num_deleted;
      }

      first.block_->occupied -= num_deleted;
      return num_deleted;
    }
    // Destroy all valid elements within [first, last), the iterator must point to a same block.
    // This function will remove the hole when iterating, but will not recover the hole info.
    constexpr Skipfield wipe( const_iterator first, const_iterator last ) noexcept
    {
      assert( first != last );
      assert( first.block_ == last.block_ );
      destroy( std::addressof( first.mut() ) );
      Skipfield num_deleted = 1;
      for ( auto iter = first;; ) {
        if ( *( ++iter.skipfield_ ) > 0 ) {
          iter.element_ += *iter.skipfield_;
          remove_hole( iter.block_, iter.element_->index );
          iter.skipfield_ += *iter.skipfield_;
        }
        ++iter.element_;
        if ( iter == last )
          break;
        destroy( std::addressof( iter.mut() ) );
        ++num_deleted;
      }
      first.block_->occupied -= num_deleted;
      return num_deleted;
    }

    // Destroy all elements on the block starting from `first` itself.
    // This function will update everything about the hole info.
    NEST_FORCEINLINE constexpr Skipfield remove( const_iterator first ) noexcept
    {
      const auto num_deleted = wipe( first );
      if ( first.block_->occupied > 0 )
        // `wipe` deletes all holes accessed during traversal, including the last one;
        // therefore, clearly, no valid hole exists after first once `wipe` has been executed
        add_suffix_hole( first.block_, first.offset(), first.block_->capacity - first.offset() );
      else
        first.block_->first_hole = Index::npos;
      return num_deleted;
    }
    // Destroy all valid elements within [first, last), the iterator must point to a same block.
    // This function will update everything about the hole info.
    NEST_FORCEINLINE constexpr Skipfield remove( const_iterator first, const_iterator last ) noexcept
    {
      const auto num_deleted = wipe( first, last );
      if ( first.block_->occupied > 0 )
        add_suffix_hole( first.block_, first.offset(), last.offset() - first.offset() );
      else
        first.block_->first_hole = Index::npos;
      return num_deleted;
    }
    // Destroy all the content in the block.
    // This function will delete the entire hole linked list.
    NEST_FORCEINLINE constexpr Skipfield remove( Chunk block ) noexcept
    {
      assert( block->occupied > 0 );
      purge( iterator::start_of( block ) );
      block->first_hole = Index::npos;
      return std::exchange( block->occupied, 0 );
    }

    // Eliminate all the elements and blocks in the list.
    constexpr size_type eliminate( AreaAlloc& area_alloc, Chunk& busy ) noexcept
    {
      assert( busy != nullptr );
      size_type num_eliminated = 0;
      do {
        purge( iterator::start_of( busy ) );
        num_eliminated += busy->capacity;
        deallocate( area_alloc, std::exchange( busy, busy->next ) );
      } while ( busy != nullptr );
      return num_eliminated;
    }

    // Relocate the element from `src` to `dst`, the number of relocated elements will not exceed `limits`.
    // This function will not advance the `src` to the next block.
    template<typename U, bool Const>
    constexpr U* relocate( U* dst, Iterator<Const>& src, Skipfield limits )
    { // Currently, U is either Entry or Tp.
      using Category = std::conditional_t<Const, const Tp&, Tp&&>;
      assert( src != Iterator<Const>() );
      assert( src.exhausted() == false );
      assert( dst != nullptr );
      assert( limits > 0 );
      details::utils::attempt(
        [&] {
          if constexpr ( std::is_same_v<U, Entry>
                         && details::traits::AllocatorTriviallyConstructible<Alloc, Tp, Category>
                         && std::is_trivially_copyable_v<Tp> ) {
            // If there are optimization opportunities, then adopt block-based iteration.
            do {
              if ( const auto visible_len = (std::min)( limits, src.rest() );
                   !std::is_constant_evaluated()
                   && ( ( src.element_ == src.block_->element
                          && src.block_->occupied == src.block_->capacity )
                        || details::utils::all_zero(
                          std::span( std::to_address( src.skipfield_ ),
                                     std::to_address( src.skipfield_ ) + visible_len ) ) ) ) {
                // A trivially-copyable range can be bulk-copied only when the visible portion
                // contains no erased slots.
                // At the beginning of a block we can establish this from the block's occupancy metadata;
                // otherwise the skipfield must be zero throughout the visible range.
                const auto num_copied = (std::min<size_type>)( src.block_->occupied, visible_len );
                std::memcpy( static_cast<void*>( dst ),
                             details::utils::pointer_cast<const void*>( src.element_ ),
                             num_copied * sizeof( Entry ) );
                dst += num_copied;
                limits -= num_copied;
                if ( !src.advance( num_copied ) )
                  // we get the sentinel of the current block.
                  break;
              } else
                do {
                  if constexpr ( Const )
                    construct( dst, *src );
                  else if constexpr ( !std::is_copy_constructible_v<Tp> )
                    construct( dst, std::move( *src ) );
                  else
                    construct( dst, std::move_if_noexcept( *src ) );
                  ++dst;
                  --limits;
                  if ( !src.advance() )
                    break;
                } while ( limits > 0 );
            } while ( limits > 0 && !src.exhausted() );
          } else
            // clang-format off
            // For types that are not trivially copyable,
            // here is no difference between manually looping and invoking `std::uninitialized_*` functions,
            // as both approaches ultimately call placement new (if the allocator does not provide a construct function).
            // clang-format on
            do {
              if constexpr ( Const )
                construct( dst, *src );
              else if constexpr ( !std::is_copy_constructible_v<Tp> )
                construct( dst, std::move( *src ) );
              else
                construct( dst, std::move_if_noexcept( *src ) );
              ++dst;
              if ( !src.advance() )
                break;
            } while ( --limits > 0 );
        },
        [&, origin = dst] {
          if ( origin != dst )
            purge( origin, dst );
        } );
      return dst;
    }
    template<typename U, bool Const>
    NEST_FORCEINLINE constexpr U* relocate( U* dest, Iterator<Const>&& src, Skipfield limits )
    { return relocate( dest, src, limits ); }

    // Transfer the elements on the block pointed to by `src` to the block pointed to by dest.
    // When an exception is thrown, this method will not attempt to destruct the already completed elements,
    // but will ensure the integrity of the target block.
    template<std::derived_from<Filler> Output, bool Const>
    constexpr Skipfield transfer( Output& dst, Iterator<Const>& src )
    {
      assert( dst.block_ != src.block_ );
      assert( dst.block_->occupied < dst.block_->capacity );
      assert( src.block_->occupied > 0 );
      Skipfield total_relocated = 0;
      return details::utils::ensure(
        [&] {
          do {
            const auto target          = std::to_address( dst.element_ );
            const auto tail            = relocate( target, src, dst.rest() );
            const auto num_constructed = tail - target;
            if ( std::is_constant_evaluated() )
              std::fill( dst.skipfield_, dst.skipfield_ + num_constructed, 0u );
            else
              std::memset( details::utils::pointer_cast<void*>( dst.skipfield_ ),
                           0,
                           num_constructed * sizeof( Skipfield ) );
            total_relocated += num_constructed;
            if ( !dst.advance( num_constructed ) )
              break;
          } while ( !src.exhausted() );
          return total_relocated;
        },
        [&] {
          dst.block_->occupied += total_relocated;
          if ( total_relocated > 0 && dst.rest() > 0 ) {
            if constexpr ( std::is_same_v<Output, Filler> )
              build_hole( dst.block_, dst.offset(), dst.rest() );
            else
              fix_hole( dst.skipfield_, dst.rest() );
          }
        } );
    }
    template<bool Const>
    NEST_FORCEINLINE constexpr Skipfield transfer( std::derived_from<Filler> auto& dest,
                                                   Iterator<Const>&& src )
    { return transfer( dest, src ); }

    /// @brief Due to the operation sequence, if there is a hollow block, it must be the first block of List.
    ///        And there is only one hollow block in the List.
    /// @return (List, total_size)
    template<bool Const>
    constexpr std::pair<Chunk, size_type> migrate( Chunk& idle, Iterator<Const>& source )
    {
      size_type num_transferred = 0;
      Chunk list                = nullptr;
      auto hole                 = Filler::from( idle );
      details::utils::attempt(
        [&] {
          while ( true ) {
            while ( true ) {
              const auto target          = std::to_address( hole.element_ );
              const auto next_dest       = relocate( target, source, hole.rest() );
              const auto num_constructed = static_cast<Skipfield>( next_dest - target );
              num_transferred += num_constructed;
              hole.block_->occupied += num_constructed;
              const auto exhausted = source.exhausted() && !source.next();
              if ( !hole.advance( num_constructed ) || exhausted )
                break;
              assert( std::to_address( hole.element_ ) == next_dest );
            }

            if ( hole.block_->occupied == hole.block_->capacity ) {
              if ( std::is_constant_evaluated() )
                std::fill( hole.block_->skipfield, hole.block_->skipfield + hole.block_->capacity, 0u );
              else
                std::memset( details::utils::pointer_cast<void*>( hole.block_->skipfield ),
                             0,
                             hole.block_->capacity * sizeof( Skipfield ) );
              attach( list, detach( idle ) );
              if ( idle == nullptr )
                break;
              hole = Filler::from( idle );
            } else if ( source.exhausted() ) {
              assert( hole.block_->occupied < hole.block_->capacity );
              if ( std::is_constant_evaluated() )
                std::fill( hole.block_->skipfield, hole.skipfield_, 0u );
              else
                std::memset( details::utils::pointer_cast<void*>( hole.block_->skipfield ),
                             0,
                             hole.offset() * sizeof( Skipfield ) );
              build_hole( hole.block_, hole.offset(), hole.block_->capacity - hole.offset() );
              attach( list, detach( idle ) );
              break;
            }
          }
        },
        [&, origin = source] {
          // Revert the modifications to form a complete transaction.
          if ( hole.block_->occupied > 0 )
            purge( std::to_address( hole.block_->element ), std::to_address( hole.element_ ) );
          source = origin;
          while ( list != nullptr ) {
            purge( iterator::start_of( list ) );
            attach( idle, detach( list ) );
          }
        } );

      return { list, num_transferred };
    }

    /// @brief Reconstruct all the blocks from the source.
    /// @return See `transfer_to`.
    template<bool Const>
    constexpr std::pair<Chunk, size_type> rebuild_from( AreaAlloc& area_alloc,
                                                        Iterator<Const> source,
                                                        size_type total_size,
                                                        HiveLimits limits )
    {
      auto [blanks, total_capacity] = reserve_for( area_alloc, total_size, limits );
      return details::utils::attempt(
        [&] {
          const auto [list, num_transferred] = migrate( blanks, source );
          assert( num_transferred == total_size );
          return std::make_pair( list, total_capacity );
        },
        [&] {
          assert( blanks != nullptr );
          discard( area_alloc, blanks );
        } );
    }

    template<std::input_iterator Iter>
    constexpr void fill_with( Entry* dest, Iter& src, Skipfield count )
    {
      if ( _trivially_constructible_v<std::iter_reference_t<Iter>> && !std::is_constant_evaluated() )
        src = std::ranges::uninitialized_copy_n( src, count, dest, std::unreachable_sentinel ).in;
      else {
        Skipfield num_constructed = 0;
        details::utils::attempt(
          [&] {
            do {
              if ( std::is_constant_evaluated() )
                std::allocator_traits<Alloc>::construct( this->allocator(), dest, std::in_place, *src );
              else
                std::allocator_traits<Alloc>::construct( this->allocator(),
                                                         reinterpret_cast<Tp*>( dest ),
                                                         *src );
              ++src;
              ++dest;
              ++num_constructed;
            } while ( num_constructed < count );
          },
          [&, origin = dest] {
            if ( num_constructed > 0 )
              purge( std::to_address( origin ), dest );
          } );
      }
    }
    constexpr void fill_with( Entry* dest, const Tp& value, Skipfield count )
    {
      if ( _trivially_constructible_v<const Tp&> && !std::is_constant_evaluated() )
        std::ranges::uninitialized_fill_n( dest, count, value );
      else {
        Skipfield num_constructed = 0;
        details::utils::attempt(
          [&] {
            do {
              if ( std::is_constant_evaluated() )
                std::allocator_traits<Alloc>::construct( this->allocator(), dest, std::in_place, value );
              else
                std::allocator_traits<Alloc>::construct( this->allocator(),
                                                         reinterpret_cast<Tp*>( dest ),
                                                         value );
              ++dest;
              ++num_constructed;
            } while ( num_constructed < count );
          },
          [&, origin = dest] {
            if ( num_constructed > 0 )
              purge( std::to_address( origin ), dest );
          } );
      }
    }

    // Convert an empty block into a hollow block.
    template<typename... Args>
      requires std::constructible_from<Tp, Args...>
    NEST_FORCEINLINE constexpr iterator fill_blank( Chunk blank, Args&&... args )
    {
      assert( blank->occupied == 0 );
      assert( blank->capacity >= 1 );
      auto hole = Filler::from( blank );
      hole.occupy( this->allocator(), std::forward<Args>( args )... );
      ++hole.block_->occupied;
      build_hole( blank, 1, blank->capacity - 1 );
      return static_cast<iterator>( hole );
    }

    // Fill a batch data into an empty block and convert it into a hollow block (if count < capacity).
    constexpr void fill_blank( Chunk blank, std::input_iterator auto& iter, Skipfield count )
    {
      assert( count > 0 );
      assert( blank->occupied == 0 );
      assert( count <= blank->capacity );
      fill_with( std::to_address( blank->element ), iter, count );
      if ( std::is_constant_evaluated() )
        std::fill_n( std::to_address( blank->skipfield ), count, 0 );
      else
        std::memset( details::utils::pointer_cast<void*>( blank->skipfield ),
                     0,
                     count * sizeof( Skipfield ) );
      blank->occupied = count;
      if ( count < blank->capacity )
        build_hole( blank, count, blank->capacity - count );
    }
    // Fill the empty blank with `const Tp&` and convert it into a hollow block (if count < capacity).
    constexpr void fill_blank( Chunk blank, const Tp& value, Skipfield count )
    {
      assert( count > 0 );
      assert( blank->occupied == 0 );
      assert( count <= blank->capacity );
      fill_with( std::to_address( blank->element ), value, count );
      if ( std::is_constant_evaluated() )
        std::fill_n( std::to_address( blank->skipfield ), count, 0 );
      else
        std::memset( details::utils::pointer_cast<void*>( blank->skipfield ),
                     0,
                     count * sizeof( Skipfield ) );
      blank->occupied = static_cast<Skipfield>( count );
      if ( count < blank->capacity )
        build_hole( blank, count, blank->capacity - count );
    }

    // Rebuild the current hive from `cursor`, `*this` must be empty.
    // This function will first consider reusing the existing idle blocks.
    template<bool Const>
    constexpr void fill_from( Iterator<Const> cursor, size_type total_size )
    {
      assert( empty() == true );
      if ( total_size == 0 )
        return;
      if ( vacuum_ != nullptr ) {
        auto [list, num_transferred] = migrate( vacuum_, cursor );
        if ( list->occupied < list->capacity )
          add_hollow( hollow_, list );
        concat( head_, list );
        occupied_ += num_transferred;
        total_size -= num_transferred;
      }
      details::utils::attempt(
        [&] {
          if ( !cursor.exhausted() ) {
            AreaAlloc area_alloc { this->allocator() };
            auto [list, new_capacity] =
              rebuild_from( area_alloc, cursor, total_size, HiveLimits( min_capacity_, max_capacity_ ) );
            if ( list->occupied < list->capacity )
              add_hollow( hollow_, list );
            concat( head_, list );
            occupied_ += total_size;
            capacity_ += new_capacity;
          }
        },
        [this] { clear(); } );
    }

    // Introduce elements into current hive, the Source is either a forward iterator or const Tp&.
    template<typename Source>
      requires std::same_as<std::decay_t<Source>, Tp> || std::input_iterator<std::decay_t<Source>>
    constexpr void introduce( Source&& source, size_type count )
    {
      if ( hollow_ != nullptr ) {
        auto hole = Muncher::from( hollow_ );
        while ( true ) {
          const auto num_constructed = (std::min<size_type>)( hole.rest(), count );
          fill_with( std::to_address( hole.element_ ), source, num_constructed );
          if ( std::is_constant_evaluated() )
            std::fill_n( std::to_address( hole.skipfield_ ), num_constructed, 0 );
          else
            std::memset( details::utils::pointer_cast<void*>( hole.skipfield_ ),
                         0,
                         num_constructed * sizeof( Skipfield ) );
          hole.block_->occupied += num_constructed;
          occupied_ += num_constructed;
          count -= num_constructed;
          if ( !hole.advance( num_constructed ) ) {
            assert( hole.block_->occupied == hole.block_->capacity );
            remove_hollow( hollow_, hole.block_ );
            if ( count == 0 || hollow_ == nullptr )
              break;
            hole = Muncher::from( hollow_ );
          } else if ( count == 0 ) {
            assert( hole.rest() > 0 );
            fix_hole( hole.skipfield_, hole.rest() );
            return;
          }
        }
      }

      if ( count == 0 )
        return;
      const auto consume = [&]( Chunk& list ) {
        const auto num_constructed = (std::min<size_type>)( list->capacity, count );
        fill_blank( list, source, static_cast<Skipfield>( num_constructed ) );
        occupied_ += num_constructed;
        count -= num_constructed;
        if ( num_constructed < list->capacity )
          add_hollow( hollow_, list );
        attach( head_, detach( list ) );
        if ( count == 0 )
          return false;
        return true;
      };

      while ( vacuum_ != nullptr )
        if ( !consume( vacuum_ ) )
          return;

      AreaAlloc area_alloc { this->allocator() };
      const auto [blanks, new_capacity] =
        reserve_for( area_alloc, count, HiveLimits( min_capacity_, max_capacity_ ) );
      concat( vacuum_, blanks );
      capacity_ += new_capacity;
      while ( true )
        if ( !consume( vacuum_ ) )
          return;
    }
    template<std::input_iterator First>
    constexpr void introduce( First first, std::sentinel_for<First> auto sentinel )
    {
      // bulk insertion to avoid repeatedly rebuilding the index
      if ( hollow_ != nullptr ) {
        Skipfield num_written = 0;
        auto hole             = Muncher::from( hollow_ );
        details::utils::ensure(
          [&] {
            while ( true ) {
              hole.occupy( this->allocator(), *first );
              ++num_written;
              // The hole pointer must always point to the next element that has not yet been accessed
              const auto within_block = hole.advance();
              ++first;

              if ( !within_block ) {
                remove_hollow( hollow_, hole.block_ );
                if ( hollow_ != nullptr && first != sentinel ) {
                  hole.block_->occupied += num_written;
                  occupied_ += num_written;
                  num_written = 0;
                } else
                  break;
                hole = Muncher::from( hollow_ );
              } else if ( first == sentinel )
                break;
            }
          },
          [&]() noexcept {
            if ( num_written == 0 ) [[unlikely]]
              return;
            hole.block_->occupied += num_written;
            occupied_ += num_written;
            if ( hole.rest() > 0 )
              fix_hole( hole.skipfield_, hole.rest() );
          } );
      }

      if ( first == sentinel )
        return;
      const auto consume = [&]( Chunk& list ) {
        auto hole = Filler::from( list );
        details::utils::ensure(
          [&] {
            do {
              hole.occupy( this->allocator(), *first );
              ++hole.block_->occupied;
              hole.advance();
              ++first;
            } while ( hole.rest() > 0 && first != sentinel );
          },
          [&]() noexcept {
            if ( hole.block_->occupied == 0 ) [[unlikely]]
              return;
            if ( hole.rest() > 0 )
              build_hole( hole.block_, hole.offset(), hole.rest() );
          } );
        if ( hole.rest() > 0 )
          add_hollow( hollow_, list );
        attach( head_, detach( list ) );
        occupied_ += hole.block_->occupied;
        return first != sentinel;
      };

      while ( vacuum_ != nullptr )
        if ( !consume( vacuum_ ) )
          return;

      AreaAlloc area_alloc { this->allocator() };
      do {
        const auto new_cap = next_capacity();
        attach( vacuum_, allocate( area_alloc, new_cap ) );
        capacity_ += new_cap;
      } while ( consume( vacuum_ ) );
    }

    template<typename Comp>
    constexpr void direct_sort( Tp* buffer, Comp&& comp )
    {
      auto tail = buffer; // used to mark the destruction zone
      details::utils::attempt(
        [&] {
          auto iter = begin();
          do
            tail = relocate( tail, iter, ( std::numeric_limits<Skipfield>::max )() );
          while ( tail < buffer + occupied_ && ( !iter.exhausted() || iter.next() ) );
          assert( tail == buffer + occupied_ );
          std::ranges::sort( buffer, buffer + occupied_, std::forward<Comp>( comp ) );

          iter = begin();
          do
            *( iter++ ) = std::move( *( buffer++ ) );
          while ( !iter.exhausted() );
        },
        [&, origin = buffer]() mutable {
          if constexpr ( !std::is_trivially_copyable_v<Tp> && std::is_nothrow_move_constructible_v<Tp>
                         && !std::is_nothrow_invocable_r_v<bool, Comp, Tp&, Tp&> ) {
            // According to the implementation of `relocate`,
            // at this point all elements have definitely been moved to the buffer,
            // and an exception was thrown during the sorting process;
            // we need to write all elements back.
            assert( tail == origin + occupied_ );
            // And the exception must be thrown by Comp, not by the construction process.
            for ( auto iter = begin(); !iter.exhausted(); ++iter )
              *iter = std::move( *( origin++ ) );
          } else
            (void)origin;
        },
        [&, origin = buffer]() noexcept {
          if ( origin != tail )
            purge( origin, tail );
        } );
    }
    template<typename Ordinal, typename Comp>
    constexpr void indirect_sort( Tp** buffer, Ordinal* mapping, Comp&& comp )
    {
      // used to mark the destruction zone of size_type (in case the size_type is not a scalar type)
      auto tail = mapping;
      details::utils::ensure(
        [&] {
          size_type count = 0;
          for ( auto iter = begin(); iter != end(); ++iter, ++tail, ++count ) {
            // the pointer is a scalar type, we don't need to construct it.
            buffer[count] = std::addressof( *iter );
            std::construct_at( tail, count );
          }

          std::ranges::sort( mapping, tail, std::forward<Comp>( comp ), [&]( size_type i ) noexcept -> Tp& {
            return *buffer[i];
          } );

          // permutation cycle
          count = 0;
          do {
            while ( mapping[count] != count ) {
              std::ranges::iter_swap( buffer[count], buffer[mapping[count]] );
              std::ranges::swap( mapping[count], mapping[mapping[count]] );
            }
            ++count;
          } while ( count < occupied_ );
        },
        [&] {
          if ( !std::is_trivially_destructible_v<Ordinal> )
            while ( mapping != tail )
              std::destroy_at( mapping++ );
        } );
    }

    NEST_FORCEINLINE constexpr void interchange( Hive& other )
    {
      std::ranges::swap( head_, other.head_ );
      std::ranges::swap( vacuum_, other.vacuum_ );
      std::ranges::swap( hollow_, other.hollow_ );
      std::ranges::swap( occupied_, other.occupied_ );
      std::ranges::swap( capacity_, other.capacity_ );
      std::ranges::swap( max_capacity_, other.max_capacity_ );
      std::ranges::swap( min_capacity_, other.min_capacity_ );
    }

    friend constexpr size_type erase_if( Hive& hive, auto pred )
    {
      if ( hive.empty() )
        return 0;

      size_type total_erased     = 0;
      size_type currently_erased = 0;
      iterator first;
      auto cursor = hive.begin();
      while ( true ) {
        // block-based iteration
        const bool satisfied    = std::invoke( pred, *cursor );
        // The most recently identified element, not the last-tail element.
        const auto last         = cursor;
        const bool within_block = cursor.advance();
        currently_erased += static_cast<size_type>( satisfied );
        if ( satisfied && currently_erased == 1 )
          first = last;
        if ( !satisfied || !within_block ) {
          if ( currently_erased == 0 ) {
            assert( satisfied == false );
            if ( within_block || cursor.next() )
              continue;
            break;
          }

          const auto no_more_block = !within_block && !cursor.next();
          const auto full          = first.block_->occupied == first.block_->capacity;
          if ( satisfied && !within_block )
            hive.remove( first );
          else {
            assert( satisfied == false );
            hive.remove( first, last );
          }
          if ( first.block_->occupied == 0 ) {
            if ( !full )
              remove_hollow( hive.hollow_, first.block_ );
            if ( first.block_ != hive.head_ ) {
              unlink( hive.head_, first.block_ );
              attach( hive.vacuum_, first.block_ );
            } else
              attach( hive.vacuum_, detach( hive.head_ ) );
          } else if ( full ) {
            assert( first.block_->occupied < first.block_->capacity );
            add_hollow( hive.hollow_, first.block_ );
          }
          hive.occupied_ -= currently_erased;
          total_erased += currently_erased;
          if ( no_more_block )
            break;
          currently_erased = 0;
        }
      }
      return total_erased;
    }
    NEST_FORCEINLINE friend constexpr size_type erase( Hive& hive, const Tp& value )
    {
      return erase_if( hive, [&]( const auto& ele ) { return ele == value; } );
    }
  };

  template<typename InputIt, typename Alloc = std::allocator<std::iter_value_t<InputIt>>>
  Hive( InputIt, InputIt, Alloc = Alloc() ) -> Hive<std::iter_value_t<InputIt>, Alloc>;

  template<typename InputIt, typename Alloc = std::allocator<std::iter_value_t<InputIt>>>
  Hive( InputIt, InputIt, HiveLimits, Alloc = Alloc() ) -> Hive<std::iter_value_t<InputIt>, Alloc>;

#ifdef __cpp_lib_containers_ranges
  template<std::ranges::input_range R, typename Alloc = std::allocator<std::ranges::range_value_t<R>>>
  Hive( std::from_range_t, R&&, Alloc = Alloc() ) -> Hive<std::ranges::range_value_t<R>, Alloc>;

  template<std::ranges::input_range R, typename Alloc = std::allocator<std::ranges::range_value_t<R>>>
  Hive( std::from_range_t, R&&, HiveLimits, Alloc = Alloc() ) -> Hive<std::ranges::range_value_t<R>, Alloc>;
#endif
} // namespace nest

#endif
