#ifndef STF_BIOSIG_MSVC_COMPAT_H
#define STF_BIOSIG_MSVC_COMPAT_H

#ifdef _MSC_VER

#ifndef __WIN32__
#define __WIN32__ 1
#endif

#if _MSC_VER >= 1600
#include <BaseTsd.h>
#ifndef _SSIZE_T_DEFINED
typedef SSIZE_T ssize_t;
#define _SSIZE_T_DEFINED
#endif
#endif

#if !defined(__clang__) && !defined(__attribute__)
#define __attribute__(args)
#endif

#ifdef STF_BIOSIG_MSVC_BUILD
#include <malloc.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define strcasecmp _stricmp
#define strncasecmp _strnicmp
#define strtok_r strtok_s
#ifndef __cplusplus
#define timezone _timezone
#endif
#ifndef alloca
#define alloca _alloca
#endif

#ifndef __clang__
#define __builtin_bswap16 _byteswap_ushort
#define __builtin_bswap32 _byteswap_ulong
#define __builtin_bswap64 _byteswap_uint64
#endif
#endif

#endif
#endif
