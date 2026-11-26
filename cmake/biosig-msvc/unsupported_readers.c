#include "biosig.h"

static int biosig_unsupported(HDRTYPE *hdr, const char *feature) {
    biosigERROR(hdr, B4C_FORMAT_UNSUPPORTED, feature);
    return -1;
}

void sopen_acqbiopac_read(HDRTYPE *hdr) {
    biosigERROR(hdr, B4C_FORMAT_UNSUPPORTED, "SOPEN(ACQ): unsupported in this MSVC build");
}

void sopen_biosigdump_read(HDRTYPE *hdr) {
    biosigERROR(hdr, B4C_FORMAT_UNSUPPORTED, "SOPEN(BIOSIGDUMP): unsupported in this MSVC build");
}

int sopen_fiff_read(HDRTYPE *hdr) {
    return biosig_unsupported(hdr, "SOPEN(FIFF): unsupported in this MSVC build");
}

int sopen_nicoletE_read(HDRTYPE *hdr) {
    return biosig_unsupported(hdr, "SOPEN(NICOLET): unsupported in this MSVC build");
}

int sopen_rhd2000_read(HDRTYPE *hdr) {
    return biosig_unsupported(hdr, "SOPEN(RHD2000): unsupported in this MSVC build");
}

int sopen_rhs2000_read(HDRTYPE *hdr) {
    return biosig_unsupported(hdr, "SOPEN(RHS2000): unsupported in this MSVC build");
}

int sopen_intan_clp_read(HDRTYPE *hdr) {
    return biosig_unsupported(hdr, "SOPEN(INTAN CLP): unsupported in this MSVC build");
}

int sopen_hdf5(HDRTYPE *hdr) {
    return biosig_unsupported(hdr, "SOPEN(HDF5): unsupported in this MSVC build");
}

int sopen_matlab(HDRTYPE *hdr) {
    return biosig_unsupported(hdr, "SOPEN(MATLAB): unsupported in this MSVC build");
}

int sopen_sqlite(HDRTYPE *hdr) {
    return biosig_unsupported(hdr, "SOPEN(SQLITE): unsupported in this MSVC build");
}
