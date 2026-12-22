#pragma once
// same net again with a different shape
#include "ntuple.h"

#undef NTUPLE_H
#undef NTUPLE_LEN
#undef NTUPLE_STAGES
#undef NTUPLE_NS
#ifndef NTUPLE2_LEN
#define NTUPLE2_LEN 7
#endif
#ifndef NTUPLE2_STAGES
#define NTUPLE2_STAGES 5
#endif
#define NTUPLE_LEN NTUPLE2_LEN
#define NTUPLE_STAGES NTUPLE2_STAGES
#define NTUPLE_NS ntuple2
#include "ntuple.h"
#undef NTUPLE_NS
