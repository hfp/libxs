# ROOTDIR avoid abspath to match Makefile targets
ROOTDIR := $(subst //,,$(dir $(firstword $(MAKEFILE_LIST)))/)
PROJECT := libxs
# Source and scripts locations
ROOTINC := $(ROOTDIR)/$(PROJECT)
ROOTSCR := $(ROOTDIR)/scripts
ROOTSRC := $(ROOTDIR)/src
# Project directory structure
INCDIR := $(PROJECT)
SCRDIR := scripts
TSTDIR := tests
BLDDIR := obj
SRCDIR := src
OUTDIR := lib
BINDIR := bin
SPLDIR := samples
DOCDIR := documentation

# subdirectories (relative) to PREFIX (install targets)
PINCDIR ?= include/$(PROJECT)
PSRCDIR ?= src
POUTDIR ?= lib
PPKGDIR ?= lib/pkgconfig
PCMKDIR ?= lib/cmake/$(PROJECT)
PMODDIR ?= lib
PBINDIR ?= $(BINDIR)
PTSTDIR ?= $(TSTDIR)
PSHRDIR ?= share/$(PROJECT)
PDOCDIR ?= share/doc/$(PROJECT)
LICFDIR ?= $(PDOCDIR)
LICFILE ?= LICENSE.md

# initial default flags: RPM_OPT_FLAGS are usually NULL
CFLAGS := $(RPM_OPT_FLAGS)
CXXFLAGS := $(RPM_OPT_FLAGS)
FCFLAGS := $(RPM_OPT_FLAGS)

# Enable thread-local cache (registry)
# 0: "disable", 1: "enable", or small power-of-two number.
CACHE ?= 1

# Specify the size of a cacheline (Bytes)
CACHELINE ?= 64

# Determines if the library is thread-safe
THREADS ?= 1

# 0: link all dependencies as specified for the target
# 1: attempt to avoid dependencies if not referenced
ASNEEDED ?= 0

# Attempts to pin OpenMP based threads
AUTOPIN ?= 0
ifneq (0,$(AUTOPIN))
  DFLAGS += -DLIBXS_AUTOPIN
endif

# OpenMP is disabled by default and the library
# is agnostic wrt the threading runtime
OMP ?= 0

ifneq (1,$(CACHE))
  DFLAGS += -DLIBXS_CAPACITY_CACHE=$(CACHE)
endif

# disable lazy initialization and rely on ctor attribute
ifeq (0,$(INIT))
  DFLAGS += -DLIBXS_CTOR
endif

# Timeout when downloading documentation parts
TIMEOUT := 30

# fixed .state file directory (included by source), one per target
DIRSTATE = lib/$(LIBARCH)
LIBXS_BUILD_STATE = $(abspath $(DIRSTATE)/.state)

# avoid to link with C++ standard library
FORCE_CXX := 0

# enable additional/compile-time warnings
WCHECK := 1

# state to be excluded from tracking the (re-)build state
EXCLUDE_STATE := \
  DESTDIR PREFIX BINDIR CURDIR DOCDIR DOCEXT INCDIR LICFDIR OUTDIR TSTDIR TIMEOUT \
  PBINDIR PINCDIR POUTDIR PPKGDIR PMODDIR PSRCDIR PTSTDIR PSHRDIR PDOCDIR SCRDIR \
  SPLDIR SRCDIR TEST VERSION_STRING ALIAS_% LIBXS_BUILD_STATE %ROOT

# include common Makefile artifacts
include $(ROOTDIR)/Makefile.inc

# build per target (lib/<target>), lib/ refers to the latest build
OUTTOP := $(OUTDIR)
OUTDIR := $(OUTTOP)/$(LIBARCH)
BLDTOP := $(BLDDIR)
BLDDIR := $(BLDTOP)/$(LIBARCH)

# 0: static, 1: shared, 2: static and shared
ifneq (,$(filter-out file,$(origin STATIC)))
  ifneq (0,$(STATIC))
    BUILD := 0
  else # shared
    BUILD := 1
  endif
else # default
  BUILD := 2
endif

# target library for a broad range of systems
SSE ?= 1

ifneq (,$(MAXTARGET))
  DFLAGS += -DLIBXS_MAXTARGET=$(MAXTARGET)
endif

# include directories
IFLAGS += -I.
IFLAGS += -I$(call quote,$(INCDIR))

# Version numbers according to interface
VERSION_MAJOR ?= $(shell $(ROOTSCR)/tool_version.sh $(PROJECT) 1)
VERSION_MINOR ?= $(shell $(ROOTSCR)/tool_version.sh $(PROJECT) 2)
VERSION_UPDATE ?= $(shell $(ROOTSCR)/tool_version.sh $(PROJECT) 3)
VERSION_STRING ?= $(VERSION_MAJOR).$(VERSION_MINOR).$(VERSION_UPDATE)
VERSION_ALL ?= $(shell $(ROOTSCR)/tool_version.sh $(PROJECT) 0)
VERSION_API ?= $(VERSION_MAJOR)
VERSION_RELEASED ?= $(if $(filter-out 0,$(shell $(ROOTSCR)/tool_version.sh $(PROJECT) 4)),0,1)
VERSION_RELEASE ?= HEAD
VERSION_PACKAGE ?= 1

# Link shared library with correct version stamp
solink_version = $(call solink,$1,$(VERSION_MAJOR),$(VERSION_MINOR),$(VERSION_UPDATE),$(VERSION_API))

# target library for a broad range of systems
ifeq (file,$(origin AVX))
  AVX_STATIC := 0
endif
AVX_STATIC ?= $(AVX)

HEADERS_MAIN := \
          $(ROOTINC)/$(PROJECT).h \
          $(ROOTINC)/$(PROJECT)_cpuid.h \
          $(ROOTINC)/$(PROJECT)_gemm.h \
          $(ROOTINC)/$(PROJECT)_hash.h \
          $(ROOTINC)/$(PROJECT)_hist.h \
          $(ROOTINC)/$(PROJECT)_macros.h \
          $(ROOTINC)/$(PROJECT)_malloc.h \
          $(ROOTINC)/$(PROJECT)_math.h \
          $(ROOTINC)/$(PROJECT)_mem.h \
          $(ROOTINC)/$(PROJECT)_mhd.h \
          $(ROOTINC)/$(PROJECT)_mix.h \
          $(ROOTINC)/$(PROJECT)_ngram.h \
          $(ROOTINC)/$(PROJECT)_ozaki.h \
          $(ROOTINC)/$(PROJECT)_pack.h \
          $(ROOTINC)/$(PROJECT)_perm.h \
          $(ROOTINC)/$(PROJECT)_predict.h \
          $(ROOTINC)/$(PROJECT)_reg.h \
          $(ROOTINC)/$(PROJECT)_rng.h \
          $(ROOTINC)/$(PROJECT)_str.h \
          $(ROOTINC)/$(PROJECT)_sync.h \
          $(ROOTINC)/$(PROJECT)_syrk.h \
          $(ROOTINC)/$(PROJECT)_tas.h \
          $(ROOTINC)/$(PROJECT)_timer.h \
          $(ROOTINC)/$(PROJECT)_token.h \
          $(ROOTINC)/$(PROJECT)_utils.h \
          $(NULL)
HEADERS_SRC := $(wildcard $(ROOTSRC)/*.h)
HEADERS := $(HEADERS_SRC) $(HEADERS_MAIN)
SRCFILES := $(patsubst %,$(ROOTSRC)/%, \
          $(PROJECT)_cpuid_arm.c $(PROJECT)_cpuid_rv64.c $(PROJECT)_cpuid_x86.c \
          $(PROJECT)_hash.c $(PROJECT)_hist.c $(PROJECT)_main.c $(PROJECT)_malloc.c \
          $(PROJECT)_gemm.c $(PROJECT)_math.c $(PROJECT)_mem.c $(PROJECT)_mhd.c \
          $(PROJECT)_mix.c $(PROJECT)_mpi.c $(PROJECT)_ngram.c $(PROJECT)_ozaki.c $(PROJECT)_pack.c $(PROJECT)_perm.c \
          $(PROJECT)_predict.c $(PROJECT)_reg.c $(PROJECT)_rng.c $(PROJECT)_str.c \
          $(PROJECT)_sync.c $(PROJECT)_syrk.c $(PROJECT)_tas.c $(PROJECT)_textrule.c \
          $(PROJECT)_timer.c $(PROJECT)_token.c $(PROJECT)_utils.c)

OBJFILES := $(patsubst %,$(BLDDIR)/intel64/%.o,$(basename $(notdir $(SRCFILES))))

ifneq (,$(strip $(FC)))
  FTNOBJS := $(BLDDIR)/intel64/$(PROJECT)-mod.o
endif
# the Fortran runtime is linked only if the Fortran objects reference it: an executable
# linking the shared library must not have to know which compiler built the module
FTNRTGNU = $(if $(LIBGFORTRAN),$$($(NM) -u $(FTNOBJS) 2>/dev/null \
  | $(GREP) -q _gfortran_ && echo $(LIBGFORTRAN) $(call abslibrpath,$(LIBGFORTRAN))))
FTNRTIFC = $(if $(filter ifx ifort,$(call qndir,$(FC))),$(call libpath,$(FLD),$(SLDFLAGS),ifcore))
FTNRTINTEL = $(if $(FTNRTIFC),$$($(NM) -u $(FTNOBJS) 2>/dev/null \
  | $(GREP) -qE "[ _](for_|iso_c_binding_mp_)" && echo $(FTNRTIFC) $(call abslibrpath,$(FTNRTIFC))))
FTNRTLINK = $(if $(and $(FTNOBJS),$(NM)),$(FTNRTGNU) $(FTNRTINTEL))

# no warning conversion for released versions
ifneq (0,$(VERSION_RELEASED))
  WERROR := 0
endif
# no warning conversion for non-x86
#ifneq (x86_64,$(MNAME))
#  WERROR := 0
#endif
# warnings are not converted if the compiler rejects -Werror: say so
ifneq (0,$(WERROR))
ifeq (,$(strip $(WERROR_CFLAG)))
  $(info WARNING: CC=$(CC) does not accept -Werror, warnings are not converted into errors!)
endif
endif

information = \
  $(info ================================================================================) \
  $(info $(PROJUPP)$(if $(VERSION_ALL), $(VERSION_ALL)) ($(UNAME)$(if $(HOSTNAME),@$(HOSTNAME)))) \
  $(info --------------------------------------------------------------------------------) \
  $(info $(GINFO)) \
  $(info $(CINFO)) \
  $(if $(strip $(FC)),$(info $(FINFO))) \
  $(if $(strip $(FC)),$(NULL), \
  $(if $(strip $(FC_VERSION)), \
  $(info Fortran Compiler $(FC_VERSION) is outdated!), \
  $(info Fortran Compiler is disabled or missing: no Fortran interface is built!))) \
  $(info --------------------------------------------------------------------------------) \
  $(if $(ENVSTATE),$(info Environment: $(ENVSTATE)) \
  $(info --------------------------------------------------------------------------------))

ifneq (,$(strip $(TEST)))
.PHONY: run-tests
run-tests: tests
endif

.PHONY: $(PROJECT)
$(PROJECT): lib
	$(information)

.PHONY: libs
libs: clib flib

.PHONY: lib
lib: libs

.PHONY: all
all: $(PROJECT)

.PHONY: realall
realall: all samples

.PHONY: headers
headers: cheader

.PHONY: header-only
header-only: cheader

.PHONY: interface
interface: headers module

.PHONY: winterface
winterface: headers sources

.PHONY: config
config: $(INCDIR)/$(PROJECT)_version.h

$(INCDIR)/$(PROJECT)_version.h: $(INCDIR)/.make $(DIRSTATE)/.state $(ROOTDIR)/version.txt $(ROOTSCR)/tool_version.sh
	$(information)
	$(info --- $(PROJUPP) build log)
	@$(CP) -r $(ROOTSCR) . 2>/dev/null || true
	@$(CP) $(ROOTDIR)/Makefile.inc . 2>/dev/null || true
	@$(CP) $(ROOTDIR)/.md2pdf.lua . 2>/dev/null || true
	@$(CP) $(ROOTDIR)/.mktmp.sh . 2>/dev/null || true
	@$(CP) $(ROOTDIR)/.flock.sh . 2>/dev/null || true
	@$(CP) $(ROOTDIR)/.state.sh . 2>/dev/null || true
	@$(CP) $(HEADERS_MAIN) $(INCDIR) 2>/dev/null || true
	@$(CP) $(SRCFILES) $(HEADERS_SRC) $(SRCDIR) 2>/dev/null || true
	@$(ROOTSCR)/tool_version.sh $(PROJECT) -1 >$@
	@$(ROOTSCR)/tool_pkgversion.sh 2>/dev/null || true

.PHONY: cheader
cheader: $(INCDIR)/$(PROJECT)_source.h $(INCDIR)/$(PROJECT)_version.h
$(INCDIR)/$(PROJECT)_source.h: $(INCDIR)/.make $(ROOTSCR)/tool_source.sh $(HEADERS_SRC) $(SRCFILES)
	@$(ROOTSCR)/tool_source.sh >$@

define DEFINE_COMPILE_RULE
$(1): $(2) $(3) $(dir $(1))/.make
# @-rm -f $(1)
	-$(CC) $(if $(filter 0,$(WERROR)),$(4),$(filter-out $(WERROR_CFLAG),$(4)) $(WERROR_CFLAG)) -c $(2) -o $(1)
endef

ifneq (0,$(GLIBC))
  DFLAGS += -DLIBXS_BUILD=2
else
  DFLAGS += -DLIBXS_BUILD=1
endif

$(foreach OBJ,$(OBJFILES),$(eval $(call DEFINE_COMPILE_RULE, \
  $(OBJ),$(patsubst %.o,$(ROOTSRC)/%.c,$(notdir $(OBJ))), \
  $(HEADERS) $(INCDIR)/$(PROJECT)_version.h, \
  $(DFLAGS) $(if $(filter $(BLDDIR)/intel64/$(PROJECT)_main.o,$(OBJ)), \
    -DLIBXS_BUILD_STATE=\"$(LIBXS_BUILD_STATE)\") \
  $(IFLAGS) $(CTARGET) $(CFLAGS))))

$(BLDDIR)/intel64/$(PROJECT)_main.o: $(DIRSTATE)/.state

.PHONY: module
ifneq (,$(strip $(FC)))
module: $(INCDIR)/$(PROJECT).mod
ifneq ($(ABSDIR),$(HEREDIR))
$(INCDIR)/$(PROJECT).f: $(wildcard $(ROOTINC)/$(PROJECT)*.f $(ROOTINC)/$(PROJECT)*.fi $(ROOTINC)/$(PROJECT)*.F) $(INCDIR)/.make
	@$(CP) $(wildcard $(ROOTINC)/$(PROJECT)*.f $(ROOTINC)/$(PROJECT)*.fi $(ROOTINC)/$(PROJECT)*.F) $(INCDIR)
endif
# The SIMD-only OpenMP flag is filtered for the module: it enables the module's
# conditional compilation (!$ lines) and so compiles calls into the OpenMP runtime,
# but links no runtime, which left the shared library with references nothing it
# depends on resolves. The module carries no SIMD directive for it to serve.
$(BLDDIR)/intel64/$(PROJECT)-mod.o: $(BLDDIR)/intel64/.make $(DIRSTATE)/.state \
  $(ROOTDIR)/Makefile $(ROOTDIR)/Makefile.inc $(INCDIR)/$(PROJECT).f \
  $(wildcard $(INCDIR)/$(PROJECT)*.fi)
	$(FC) $(DFLAGS) $(IFLAGS) $(FCMTFLAGS) $(filter-out $(FFORM_FLAG) -fopenmp-simd -qopenmp-simd,$(FCFLAGS)) $(FTARGET) \
		-c $(INCDIR)/$(PROJECT).f -o $@ $(if $(filter 0,$(WERROR)),,$(WERROR_FCFLAG)) $(FMFLAGS) $(INCDIR)
$(INCDIR)/$(PROJECT).mod: $(BLDDIR)/intel64/$(PROJECT)-mod.o
	@if [ -e $(BLDDIR)/intel64/$(PROJECT).mod ]; then $(CP) $(BLDDIR)/intel64/$(PROJECT).mod $(INCDIR); fi
	@if [ -e $(BLDDIR)/intel64/$(PROJECT).mod ]; then $(CP) $(BLDDIR)/intel64/$(PROJECT).mod $(INCDIR); fi
	@if [ -e $(PROJECT).mod ]; then $(MV) $(PROJECT).mod $(INCDIR); fi
	@if [ -e $(PROJECT).mod ]; then $(MV) $(PROJECT).mod $(INCDIR); fi
	@if [ -e $@ ]; then $(MKDIR) -p $(OUTDIR) && $(CP) $@ $(OUTDIR); fi
	@-touch $@
else
.PHONY: $(BLDDIR)/intel64/$(PROJECT)-mod.o
.PHONY: $(INCDIR)/$(PROJECT).mod
endif

.PHONY: clib
clib: cheader $(PPKGDIR)/$(PROJECT)-static.pc $(PPKGDIR)/$(PROJECT)-shared.pc $(PCMKDIR)/$(PROJECT)Config.cmake
	@if [ -d $(OUTDIR) ]; then cd $(OUTTOP) && for LINK in *; do \
		if [ -L "$${LINK}" ]; then case "$$(readlink "$${LINK}")" in \
			/*) ;; */*) if [ -d "$$(dirname "$$(readlink "$${LINK}")")" ]; then rm -f "$${LINK}"; fi;; \
		esac; fi; \
	done && for FILE in $(LIBARCH)/*; do \
		if [ -f "$${FILE}" ]; then ln -fs "$${FILE}" .; fi; \
	done; fi
ifeq (,$(filter-out 0 2,$(BUILD)))
$(OUTDIR)/$(PROJECT).$(SLIBEXT): $(OUTDIR)/.make $(OBJFILES) $(FTNOBJS)
	$(MAKE_AR) $(OUTDIR)/$(PROJECT).$(SLIBEXT) $(call tailwords,$^)
else
.PHONY: $(OUTDIR)/$(PROJECT).$(SLIBEXT)
endif
ifeq (0,$(filter-out 1 2,$(BUILD))$(ANALYZE))
$(OUTDIR)/$(PROJECT).$(DLIBEXT): $(OUTDIR)/.make $(OBJFILES) $(FTNOBJS)
	$(LIB_SOLD) $(call solink_version,$(OUTDIR)/$(PROJECT).$(DLIBEXT)) \
		$(call tailwords,$^) $(call cleanld,$(LDFLAGS) $(CLDFLAGS)) $(FTNRTLINK)
else
.PHONY: $(OUTDIR)/$(PROJECT).$(DLIBEXT)
endif

.PHONY: flib
ifneq (,$(strip $(FC)))
flib: module clib
else
flib:
endif

# use dir not qdir to avoid quotes
SAMPLES := $(dir $(shell $(if $(GIT),$(GIT) ls-files,ls -1) $(SPLDIR)/*/Makefile 2>/dev/null))
SPLMDS := $(addprefix $(ABSDIR)/,$(shell cd $(ROOTDIR) && $(if $(GIT),$(GIT) ls-files,ls -1) \
  $(SPLDIR)/*/README.md 2>/dev/null))
DOCMDS := $(addprefix $(ABSDIR)/,$(filter-out \
    $(DOCDIR)/$(PROJECT)_present.md \
    $(DOCDIR)/$(PROJECT)_samples.md \
    $(DOCDIR)/$(PROJECT)_scripts.md \
    $(DOCDIR)/$(PROJECT)_fortran.md \
    $(DOCDIR)/$(PROJECT)_opencl.md \
    $(DOCDIR)/$(PROJECT)_contrib.md, \
  $(shell cd $(ROOTDIR) && $(if $(GIT),$(GIT) ls-files,ls -1) \
    $(DOCDIR)/$(PROJECT)_*.md 2>/dev/null)))
INSTMDS := $(DOCMDS) $(addprefix $(ABSDIR)/,$(shell cd $(ROOTDIR) && $(if $(GIT),$(GIT) ls-files,ls -1) \
    $(DOCDIR)/index.md $(DOCDIR)/LICENSE.md 2>/dev/null))
TSTSRC := $(filter-out $(TSTDIR)/headeronly_aux.c, \
  $(shell cd $(ROOTDIR) && $(if $(GIT),$(GIT) ls-files,ls -1) \
    $(TSTDIR)/*.c 2>/dev/null))
TSTMDS := $(patsubst $(TSTDIR)/%.c,$(ROOTDIR)/$(DOCDIR)/tests/%.md,$(TSTSRC))

.PHONY: samples $(SAMPLES)
samples: $(SAMPLES)
$(SAMPLES): $(if $(XLIB),libs)
	@$(FLOCK) $@ "$(MAKE)"

.PHONY: test-all
test-all: tests

.PHONY: test
test: tests

.PHONY: drytest
drytest: build-tests

.PHONY: build-tests
build-tests: $(if $(XLIB),libs)
	@$(FLOCK) $(ROOTDIR)/$(TSTDIR) "$(MAKE) --no-print-directory"

.PHONY: tests
tests: $(if $(XLIB),libs)
	@$(FLOCK) $(ROOTDIR)/$(TSTDIR) "$(MAKE) --no-print-directory test"

$(ROOTDIR)/$(DOCDIR)/index.md: $(ROOTDIR)/$(DOCDIR)/.make $(ROOTDIR)/Makefile $(ROOTDIR)/README.md
	@$(SED) $(DOC_MD_SED) <$(ROOTDIR)/README.md >$@
	@$(CP) $(ROOTDIR)/LICENSE.md $(ROOTDIR)/$(DOCDIR)/LICENSE.md

$(ROOTDIR)/$(DOCDIR)/$(PROJECT)_scripts.md: $(ROOTDIR)/$(DOCDIR)/.make $(ROOTDIR)/Makefile $(ROOTSCR)/README.md
	@$(SED) $(DOC_MD_SED) <$(ROOTSCR)/README.md >$@

$(ROOTDIR)/$(DOCDIR)/$(PROJECT)_samples.md: $(ROOTDIR)/$(DOCDIR)/.make $(ROOTDIR)/$(DOCDIR)/$(SPLDIR)/.make $(ROOTDIR)/Makefile $(SPLMDS)
	@for MD in $(SPLMDS); do \
		$(SED) $(DOC_MD_SED) \
			<$${MD} >$(ROOTDIR)/$(DOCDIR)/$(SPLDIR)/$(PROJECT)_$$(basename $$(dirname $${MD})).md; \
	done
	@for MD in $(SPLMDS); do cat $${MD} && echo; done | $(SED) \
		-e 's/^#/##/' \
		$(DOC_HTML_SED) \
		-e '/^----*$$/d' \
		-e '1s/^/# [$(PROJUPP) Samples](https:\/\/github.com\/hfp\/$(PROJECT)\/raw\/main\/$(DOCDIR)\/$(PROJECT)_samples.pdf)\n\n/' \
		>$@

MDAUTHOR := Hans Pabst
$(ROOTDIR)/$(DOCDIR)/$(PROJECT).$(DOCEXT): $(ROOTDIR)/$(DOCDIR)/.make $(ROOTDIR)/Makefile \
    $(ROOTDIR)/$(DOCDIR)/index.md $(ROOTDIR)/$(DOCDIR)/$(PROJECT)_scripts.md $(ROOTDIR)/$(DOCDIR)/$(PROJECT)_contrib.md $(DOCMDS)
	@cd $(ROOTDIR)/$(DOCDIR) && ( \
		cat $(ABSDIR)/$(DOCDIR)/index.md && echo && \
		echo "# $(PROJUPP) Domains" && \
		for DOC in $(DOCMDS); do \
			$(SED) "s/^\(##*\) /#\1 /" $${DOC} && echo; \
		done && \
		echo "# Appendix" && \
		$(SED) "s/^\(##*\) /#\1 /" $(ABSDIR)/$(DOCDIR)/$(PROJECT)_present.md && echo && \
		$(SED) "s/^\(##*\) /#\1 /" $(ABSDIR)/$(DOCDIR)/$(PROJECT)_scripts.md && echo && \
		$(SED) "s/^\(##*\) /#\1 /" $(ABSDIR)/$(DOCDIR)/$(PROJECT)_contrib.md && echo; ) \
	| $(SED) $(DOC_HTML_SED) \
	| $(call md2pdf,$(PROJUPP) Documentation,$(MDAUTHOR),$(call qndir,$@))

MDFILE := $(ROOTDIR)/$(DOCDIR)/$(PROJECT)_samples.md
DOCFILE := $(if $(filter file,$(origin MDFILE)),$(ROOTDIR)/$(DOCDIR)/$(PROJECT)_samples,$(basename $(MDFILE))).$(DOCEXT)
$(DOCFILE): $(ROOTDIR)/Makefile $(MDFILE)
	@cat $(MDFILE) | $(call md2pdf, \
		$(if $(filter file,$(origin MDFILE)),$(PROJUPP) Sample Code Summary), \
		$(if $(filter file,$(origin MDFILE)),$(MDAUTHOR)),$@)

.PHONY: documentation
ifneq (,$(filter file,$(origin MDFILE)))
documentation: $(POLICYMDS) $(ROOTDIR)/$(DOCDIR)/$(PROJECT).$(DOCEXT) $(DOCFILE)
else
documentation: $(DOCFILE)
endif

.PHONY: mkdocs
mkdocs: $(POLICYMDS) mkdocs-tests $(ROOTDIR)/$(DOCDIR)/index.md \
    $(ROOTDIR)/$(DOCDIR)/$(PROJECT)_scripts.md $(ROOTDIR)/$(DOCDIR)/$(PROJECT)_samples.md
#	@mkdocs build --clean
	@mkdocs serve

.PHONY: mkslides
SLIDES ?= ozaki
mkslides:
#	@mkslides build $(DOCDIR)/$(SLIDES) -d site/$(SLIDES)
	@mkslides serve $(DOCDIR)/$(SLIDES)

# The deck as a PDF with selectable text (scripts/deck2typst.py): it needs pandoc
# and "pip install typst", not the reveal.js toolchain, and names what is missing.
.PHONY: mkslides-pdf
mkslides-pdf:
	@$(PYTHON) $(ROOTDIR)/$(SCRDIR)/deck2typst.py $(ROOTDIR)/$(DOCDIR)/$(SLIDES)/index.md \
		$(ROOTDIR)/$(DOCDIR)/$(PROJECT)_$(SLIDES).pdf

.PHONY: mkdocs-tests
mkdocs-tests: $(TSTMDS)

# The page includes the test source when MkDocs builds, so an existing page
# is kept: a description written into it survives a change of the source.
$(ROOTDIR)/$(DOCDIR)/tests/%.md: | $(ROOTDIR)/$(TSTDIR)/%.c $(ROOTDIR)/$(DOCDIR)/tests/.make
	@TITLE=$$(printf '%s\n' "$*" | $(SED) \
		-e 's/_/ /g' \
		-e 's/-/ /g' \
		-e 's/\<\(.\)/\u\1/g' \
		-e 's/\<Fprint\>/Fingerprint/g' \
		-e 's/\<Gemm\>/GEMM/g' \
		-e 's/\<Headeronly\>/Header-Only/g' \
		-e 's/\<Hknn\>/HKNN/g' \
		-e 's/\<Mhd\>/MHD/g' \
		-e 's/\<Ngram\>/N-gram/g' \
		-e 's/\<Png\>/PNG/g' \
		-e 's/\<Str\>/String/g'); \
	echo "# $${TITLE}" >$@; \
	echo "" >>$@; \
	echo "$${TITLE} test source." >>$@
	@echo "" >>$@
	@echo '```c'  >>$@
	@echo '--8<-- "tests/$*.c"' >>$@
	@echo '```'   >>$@

.PHONY: clean
clean:
ifneq ($(call qapath,$(BLDDIR)),$(ROOTDIR))
ifneq ($(call qapath,$(BLDDIR)),$(HEREDIR))
	@-rm -rf $(BLDDIR)
endif
endif
ifneq (,$(wildcard $(BLDDIR))) # still exists
	@-rm -f $(OBJFILES) $(FTNOBJS)
	@-rm -f $(BLDDIR)/*.gcno $(BLDDIR)/*.gcda $(BLDDIR)/*.gcov
endif

.PHONY: realclean
realclean: clean
ifneq ($(call qapath,$(BLDTOP)),$(ROOTDIR))
ifneq ($(call qapath,$(BLDTOP)),$(HEREDIR))
	@-rm -rf $(BLDTOP)
endif
endif
ifneq ($(call qapath,$(OUTTOP)),$(ROOTDIR))
ifneq ($(call qapath,$(OUTTOP)),$(HEREDIR))
	@-rm -rf $(OUTTOP)
endif
endif
ifneq (,$(wildcard $(OUTTOP))) # still exists
	@-rm -f $(OUTTOP)/$(PROJECT)*.$(SLIBEXT) $(OUTTOP)/$(PROJECT)*.$(DLIBEXT)*
	@-rm -rf $(PPKGDIR) $(PCMKDIR)
endif
ifneq ($(call qapath,$(BINDIR)),$(ROOTDIR))
ifneq ($(call qapath,$(BINDIR)),$(HEREDIR))
	@-rm -rf $(BINDIR)
endif
endif
	@-rm -f $(INCDIR)/$(PROJECT)_version.h
	@-rm -f $(INCDIR)/$(PROJECT).mod

.PHONY: deepclean
deepclean: realclean
	@find . -type f \( -name .make -or -name .state \) -exec rm {} \;

.PHONY: distclean
distclean: deepclean
	@find $(ROOTDIR)/$(SPLDIR) $(ROOTDIR)/$(TSTDIR) -type f -name Makefile -exec $(FLOCK) {} \
		"$(MAKE) --no-print-directory deepclean" \; 2>/dev/null || true
	@find . -maxdepth 1 -name '$(PROJECT)*' -not -name '*.in' -not -name '$(PROJECT)' -exec rm -rf {} +

# remove existing PREFIX
CLEAN ?= 0

.PHONY: install-minimal
install-minimal: $(PROJECT)
ifneq ($(PREFIX),$(ABSDIR))
	@echo
ifneq (0,$(CLEAN))
#ifneq (,$(findstring ?$(HOMEDIR),?$(call qapath,$(PREFIX))))
	@if [ -d $(PREFIX) ]; then echo "$(PROJUPP) removing $(PREFIX)..." && rm -rf $(PREFIX) || true; fi
#endif
endif
	@echo "$(PROJUPP) installing libraries..."
	@$(MKDIR) -p $(PREFIX)/$(POUTDIR)
	@$(CP) -va $(OUTDIR)/$(PROJECT)*.$(DLIBEXT)* $(PREFIX)/$(POUTDIR) 2>/dev/null || true
	@$(CP) -v  $(OUTDIR)/$(PROJECT).$(SLIBEXT)  $(PREFIX)/$(POUTDIR) 2>/dev/null || true
	@echo
	@echo "$(PROJUPP) installing pkg-config and CMake config files..."
	@$(MKDIR) -p $(PREFIX)/$(PPKGDIR)
	@$(CP) -va $(PPKGDIR)/*.pc $(PREFIX)/$(PPKGDIR) 2>/dev/null || true
	@$(MKDIR) -p $(PREFIX)/$(PCMKDIR)
	@$(CP) -v $(PCMKDIR)/*.cmake $(PREFIX)/$(PCMKDIR) 2>/dev/null || true
	@if [ ! -e $(PREFIX)/$(PMODDIR)/$(PROJECT).env ]; then \
		$(MKDIR) -p $(PREFIX)/$(PMODDIR); \
		$(CP) -v $(OUTDIR)/$(PROJECT).env $(PREFIX)/$(PMODDIR) 2>/dev/null || true; \
	fi
	@echo
	@echo "$(PROJUPP) installing interface..."
	@$(MKDIR) -p $(PREFIX)/$(PINCDIR)
	@$(CP) -v  $(HEADERS_MAIN) $(PREFIX)/$(PINCDIR)
	@$(CP) -v  $(INCDIR)/$(PROJECT)_version.h $(PREFIX)/$(PINCDIR)
	@$(CP) -v  $(INCDIR)/$(PROJECT).h $(PREFIX)/$(PINCDIR)
	@$(CP) -v  $(wildcard $(INCDIR)/$(PROJECT)*.f $(INCDIR)/$(PROJECT)*.fi $(INCDIR)/$(PROJECT)*.F) $(PREFIX)/$(PINCDIR)
	@$(CP) -va $(INCDIR)/*.mod* $(PREFIX)/$(PINCDIR) 2>/dev/null || true
	@echo
	@echo "$(PROJUPP) installing header-only..."
	@$(MKDIR) -p $(PREFIX)/$(PINCDIR)/$(PSRCDIR)
	@$(CP) -r $(ROOTSRC)/* $(PREFIX)/$(PINCDIR)/$(PSRCDIR)
# regenerate header-only
	@$(ROOTSCR)/tool_source.sh $(PSRCDIR) >$(PREFIX)/$(PINCDIR)/$(PROJECT)_source.h
endif

.PHONY: install
install: install-minimal
ifneq ($(PREFIX),$(ABSDIR))
	@echo
	@echo "$(PROJUPP) installing documentation..."
	@$(MKDIR) -p $(PREFIX)/$(PDOCDIR)
	@$(CP) -va $(ROOTDIR)/$(DOCDIR)/*.pdf $(PREFIX)/$(PDOCDIR)
	@$(CP) -va $(INSTMDS) $(PREFIX)/$(PDOCDIR)
#	@$(CP) -v  $(ROOTDIR)/SECURITY.md $(PREFIX)/$(PDOCDIR) || true
#	@$(CP) -v  $(ROOTDIR)/version.txt $(PREFIX)/$(PDOCDIR) || true
	@$(SED) "s/^\"//;s/\\\n\"$$//;/STATIC=/d" $(DIRSTATE)/.state >$(PREFIX)/$(PDOCDIR)/build.txt 2>/dev/null || true
	@$(MKDIR) -p $(PREFIX)/$(LICFDIR)
ifneq ($(call qapath,$(PREFIX)/$(PDOCDIR)/LICENSE.md),$(call qapath,$(PREFIX)/$(LICFDIR)/$(LICFILE)))
	@$(MV) $(PREFIX)/$(PDOCDIR)/LICENSE.md $(PREFIX)/$(LICFDIR)/$(LICFILE)
endif
	@echo
	@echo "$(PROJUPP) installing build infrastructure..."
	@$(MKDIR) -p $(PREFIX)/$(PSHRDIR)
	@$(CP) -v $(ROOTDIR)/Makefile.inc $(PREFIX)/$(PSHRDIR) 2>/dev/null || true
	@$(CP) -v $(ROOTDIR)/.md2pdf.lua $(PREFIX)/$(PSHRDIR) 2>/dev/null || true
	@$(CP) -v $(ROOTDIR)/.mktmp.sh $(PREFIX)/$(PSHRDIR) 2>/dev/null || true
	@$(CP) -v $(ROOTDIR)/.flock.sh $(PREFIX)/$(PSHRDIR) 2>/dev/null || true
	@$(CP) -v $(ROOTDIR)/.state.sh $(PREFIX)/$(PSHRDIR) 2>/dev/null || true
endif

.PHONY: install-all
install-all: install build-tests
ifneq ($(PREFIX),$(ABSDIR))
	@echo
	@echo "$(PROJUPP) installing tests..."
	@$(MKDIR) -p $(PREFIX)/$(PSHRDIR)/$(PTSTDIR)
	@$(CP) -v $(basename $(wildcard $(ROOTDIR)/$(TSTDIR)/*.c)) $(PREFIX)/$(PSHRDIR)/$(PTSTDIR) 2>/dev/null || true
endif

.PHONY: install-dev
install-dev: install
ifneq ($(PREFIX),$(ABSDIR))
	@if test -t 0; then \
		echo; \
		echo "================================================================================"; \
		echo "Installing development tools does not respect a common PREFIX, e.g., /usr/local."; \
		echo "For development, consider checking out https://github.com/hfp/$(PROJECT),"; \
		echo "or perform plain \"install\" (or \"install-all\")."; \
		echo "Hit CTRL-C to abort, or wait $(WAIT) seconds to continue."; \
		echo "--------------------------------------------------------------------------------"; \
		sleep $(WAIT); \
	fi
	@echo
	@echo "$(PROJUPP) tool scripts..."
	@$(MKDIR) -p $(PREFIX)/$(SCRDIR)
	@$(CP) -v $(ROOTSCR)/tool_checkenvars.sh $(PREFIX)/$(SCRDIR) 2>/dev/null || true
	@$(CP) -v $(ROOTSCR)/tool_pexec.sh $(PREFIX)/$(SCRDIR) 2>/dev/null || true
endif

.PHONY: install-realall
install-realall: install-all install-dev samples
ifneq ($(PREFIX),$(ABSDIR))
	@echo
	@echo "$(PROJUPP) installing samples..."
	@$(MKDIR) -p $(PREFIX)/$(PSHRDIR)/$(SPLDIR)
	@for SAMPLE in $(SAMPLES); do \
		$(CP) -v $(addprefix $(ROOTDIR)/$(SPLDIR)/$${SAMPLE}/,*.x) $(PREFIX)/$(PSHRDIR)/$(SPLDIR) 2>/dev/null || true; \
	done
endif

ifeq (Windows_NT,$(UNAME))
  ALIAS_PRIVLIBS := $(call ldlib,$(LD),$(SLDFLAGS),dbghelp)
else ifneq (Darwin,$(UNAME))
  ifneq (FreeBSD,$(UNAME))
    ALIAS_PRIVLIBS := $(LIBPTHREAD) $(LIBRT) $(LIBDL) $(LIBM) $(LIBC)
  else
    ALIAS_PRIVLIBS := $(LIBDL) $(LIBM) $(LIBC)
  endif
endif

ALIAS_INCDIR := $(subst $$$$,$(if $(findstring $$$$/,$$$$$(PINCDIR)),,\$${prefix}/),$(subst $$$$$(ALIAS_PREFIX),\$${prefix},$$$$$(PINCDIR)))
ALIAS_LIBDIR := $(subst $$$$,$(if $(findstring $$$$/,$$$$$(POUTDIR)),,\$${prefix}/),$(subst $$$$$(ALIAS_PREFIX),\$${prefix},$$$$$(POUTDIR)))

PCTEMPLATE := $(ROOTSCR)/$(PROJECT).pc.in
PCSUBST_BASE = $(SED) \
  -e 's|@PROJECT@|$(PROJECT)|g' \
  -e 's|@DESCRIPTION@|Portable C library providing building blocks for memory operations, numerics, synchronization, and more|g' \
  -e 's|@URL@|https://github.com/hfp/$(PROJECT)/|g' \
  -e 's|@VERSION@|$(VERSION_STRING)|g' \
  -e 's|@PREFIX@|$(ALIAS_PREFIX)|g' \
  -e 's|@INCLUDEDIR@|$(ALIAS_INCDIR)|g' \
  -e 's|@LIBDIR@|$(ALIAS_LIBDIR)|g' \
  $(if $(ALIAS_PRIVLIBS),-e 's|@LIBS_PRIVATE@|Libs.private: $(ALIAS_PRIVLIBS)|g')
PCSUBST_STATIC = $(PCSUBST_BASE) -e 's|@LIBS@|$${libdir}/$(PROJECT).$(SLIBEXT)|g'
PCSUBST_SHARED = $(PCSUBST_BASE) -e 's|@LIBS@|-L$${libdir} -l$(patsubst lib%,%,$(PROJECT))|g'

ifeq (,$(filter-out 0 2,$(BUILD)))
$(PPKGDIR)/$(PROJECT)-static.pc: $(OUTDIR)/$(PROJECT).$(SLIBEXT) $(PPKGDIR)/.make $(PCTEMPLATE)
	@$(PCSUBST_STATIC) <$(PCTEMPLATE) >$@
	@$(MKDIR) -p $(OUTDIR)/pkgconfig && $(SED) -e 's|^libdir=\(..*\)$$|libdir=\1/$(LIBARCH)|' <$@ >$(OUTDIR)/pkgconfig/$(notdir $@)
  ifeq (,$(filter-out 0 2,$(BUILD)))
	@ln -fs $(notdir $@) $(PPKGDIR)/$(PROJECT).pc
	@ln -fs $(notdir $@) $(OUTDIR)/pkgconfig/$(PROJECT).pc
  endif
else
.PHONY: $(PPKGDIR)/$(PROJECT)-static.pc
endif

ifeq (,$(filter-out 1 2,$(BUILD)))
$(PPKGDIR)/$(PROJECT)-shared.pc: $(OUTDIR)/$(PROJECT).$(DLIBEXT) $(PPKGDIR)/.make $(PCTEMPLATE)
	@$(PCSUBST_SHARED) <$(PCTEMPLATE) >$@
	@$(MKDIR) -p $(OUTDIR)/pkgconfig && $(SED) -e 's|^libdir=\(..*\)$$|libdir=\1/$(LIBARCH)|' <$@ >$(OUTDIR)/pkgconfig/$(notdir $@)
  ifeq (,$(filter-out 1,$(BUILD)))
	@ln -fs $(notdir $@) $(PPKGDIR)/$(PROJECT).pc
	@ln -fs $(notdir $@) $(OUTDIR)/pkgconfig/$(PROJECT).pc
  endif
else
.PHONY: $(PPKGDIR)/$(PROJECT)-shared.pc
endif

.PHONY: FORCE
FORCE:

$(PPKGDIR)/$(PROJECT)-static.pc: FORCE
$(PPKGDIR)/$(PROJECT)-shared.pc: FORCE
# only the Fortran module calls into OpenMP, and only when compiled with it (OMP)
$(PCMKDIR)/$(PROJECT)Config.cmake: $(ROOTSCR)/$(PROJECT)Config.cmake $(PCMKDIR)/.make FORCE
	@$(SED) -e 's|@LIBXS_OPENMP@|$(if $(and $(strip $(FC)),$(filter-out 0,$(OMP))),ON,OFF)|g' <$< >$@
	@$(SED) -e 's|@VERSION@|$(VERSION_STRING)|g' \
		<$(ROOTSCR)/$(PROJECT)ConfigVersion.cmake.in >$(PCMKDIR)/$(PROJECT)ConfigVersion.cmake
	@$(MKDIR) -p $(OUTDIR)/cmake/$(PROJECT) && $(CP) $(PCMKDIR)/$(PROJECT)Config*.cmake $(OUTDIR)/cmake/$(PROJECT)

$(OUTDIR)/$(PROJECT).env: $(OUTDIR)/.make $(INCDIR)/$(PROJECT).h
	@echo "#%Module1.0" >$@
	@echo >>$@
	@echo "module-whatis \"$(PROJUPP) $(VERSION_STRING)\"" >>$@
	@echo >>$@
	@echo "set PREFIX \"$(ALIAS_PREFIX)\"" >>$@
	@echo "prepend-path PATH \"\$$PREFIX/bin\"" >>$@
	@echo "prepend-path LD_LIBRARY_PATH \"\$$PREFIX/lib\"" >>$@
	@echo >>$@
	@echo "prepend-path PKG_CONFIG_PATH \"\$$PREFIX/lib/pkgconfig\"" >>$@
	@echo "prepend-path LIBRARY_PATH \"\$$PREFIX/lib\"" >>$@
	@echo "prepend-path CPATH \"\$$PREFIX/include\"" >>$@

.PHONY: deb
deb:
	@if [ "$$(command -v git)" ]; then \
		VERSION_ARCHIVE_SONAME=$$($(ROOTSCR)/tool_version.sh $(PROJECT) 1); \
		VERSION_ARCHIVE=$$($(ROOTSCR)/tool_version.sh $(PROJECT) 5); \
	fi; \
	if [ "$${VERSION_ARCHIVE}" ] && [ "$${VERSION_ARCHIVE_SONAME}" ]; then \
		ARCHIVE_AUTHOR_NAME="$$(git config user.name)"; \
		ARCHIVE_AUTHOR_MAIL="$$(git config user.email)"; \
		ARCHIVE_NAME=$(PROJECT)$${VERSION_ARCHIVE_SONAME}; \
		ARCHIVE_DATE="$$(LANG=C date -R)"; \
		if [ "$${ARCHIVE_AUTHOR_NAME}" ] && [ "$${ARCHIVE_AUTHOR_MAIL}" ]; then \
			ARCHIVE_AUTHOR="$${ARCHIVE_AUTHOR_NAME} <$${ARCHIVE_AUTHOR_MAIL}>"; \
		else \
			echo "Warning: Please git-config user.name and user.email!"; \
			if [ "$${ARCHIVE_AUTHOR_NAME}" ] || [ "$${ARCHIVE_AUTHOR_MAIL}" ]; then \
				ARCHIVE_AUTHOR="$${ARCHIVE_AUTHOR_NAME}$${ARCHIVE_AUTHOR_MAIL}"; \
			fi \
		fi; \
		if ! [ -e $${ARCHIVE_NAME}_$${VERSION_ARCHIVE}.orig.tar.gz ]; then \
			git archive --prefix $${ARCHIVE_NAME}-$${VERSION_ARCHIVE}/ \
				-o $${ARCHIVE_NAME}_$${VERSION_ARCHIVE}.orig.tar.gz $(VERSION_RELEASE); \
		fi; \
		tar xf $${ARCHIVE_NAME}_$${VERSION_ARCHIVE}.orig.tar.gz; \
		cd $${ARCHIVE_NAME}-$${VERSION_ARCHIVE}; \
		$(MKDIR) -p debian/source; cd debian/source; \
		echo "3.0 (quilt)" >format; \
		cd ..; \
		echo "Source: $${ARCHIVE_NAME}" >control; \
		echo "Section: libs" >>control; \
		echo "Homepage: https://github.com/hfp/$(PROJECT)/" >>control; \
		echo "Vcs-Git: https://github.com/hfp/$(PROJECT).git" >>control; \
		echo "Maintainer: $${ARCHIVE_AUTHOR}" >>control; \
		echo "Priority: optional" >>control; \
		echo "Build-Depends: debhelper (>= 13)" >>control; \
		echo "Standards-Version: 3.9.8" >>control; \
		echo >>control; \
		echo "Package: $${ARCHIVE_NAME}" >>control; \
		echo "Section: libs" >>control; \
		echo "Architecture: amd64" >>control; \
		echo "Depends: \$${shlibs:Depends}, \$${misc:Depends}" >>control; \
		echo "Description: Portable C library providing building blocks for memory operations, numerics, synchronization, and more" >>control; \
		wget -T $(TIMEOUT) -qO- "https://api.github.com/repos/hfp/$(PROJECT)" \
		| $(SED) -n 's/ *\"description\": \"\(..*\)\".*/\1/p' \
		| fold -s -w 79 | $(SED) -e 's/^/ /' -e 's/[[:space:]][[:space:]]*$$//' >>control; \
		echo "$${ARCHIVE_NAME} ($${VERSION_ARCHIVE}-$(VERSION_PACKAGE)) UNRELEASED; urgency=low" >changelog; \
		echo >>changelog; \
		wget -T $(TIMEOUT) -qO- "https://api.github.com/repos/hfp/$(PROJECT)/releases/tags/$${VERSION_ARCHIVE}" \
		| $(SED) -n 's/ *\"body\": \"\(..*\)\".*/\1/p' \
		| $(SED) -e 's/\\r\\n/\n/g' -e 's/\\"/"/g' -e 's/\[\([^]]*\)\]([^)]*)/\1/g' \
		| $(SED) -n 's/^\* \(..*\)/\* \1/p' \
		| fold -s -w 78 | $(SED) -e 's/^/  /g' -e 's/^  \* /\* /' -e 's/^/  /' -e 's/[[:space:]][[:space:]]*$$//' >>changelog; \
		echo >>changelog; \
		echo " -- $${ARCHIVE_AUTHOR}  $${ARCHIVE_DATE}" >>changelog; \
		echo "#!/usr/bin/make -f" >rules; \
		echo "export DH_VERBOSE = 1" >>rules; \
		echo >>rules; \
		echo "%:" >>rules; \
		$$(which echo) -e "\tdh \$$@" >>rules; \
		echo >>rules; \
		echo "override_dh_auto_install:" >>rules; \
		$$(which echo) -e "\tdh_auto_install -- prefix=/usr" >>rules; \
		echo >>rules; \
		echo "13" >compat; \
		$(CP) ../LICENSE.md copyright; \
		rm -f ../$(TSTDIR)/mhd_test.mhd; \
		chmod +x rules; \
		debuild \
			-e PREFIX=debian/$${ARCHIVE_NAME}/usr \
			-e PDOCDIR=share/doc/$${ARCHIVE_NAME} \
			-e LICFILE=copyright \
			-e LICFDIR=../.. \
			-e SONAMELNK=1 \
			-e SYM=1 \
			-us -uc; \
	else \
		echo "Error: Git is unavailable or make-deb runs outside of cloned repository!"; \
	fi
