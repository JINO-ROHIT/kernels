	.amdgcn_target "amdgpu9.42-amd-amdhsa-unknown-gfx942"
	.amdhsa_code_object_version 5
	.text
	.globl	v4_global_prefetch              ; -- Begin function v4_global_prefetch
	.p2align	8
	.type	v4_global_prefetch,@function
v4_global_prefetch:                     ; @v4_global_prefetch
.Lfunc_begin0:
	.cfi_sections .debug_frame
	.cfi_startproc
; %bb.8:
	.file	1 "/root" "06_global_prefetch.py"
	.loc	1 10 0 prologue_end             ; 06_global_prefetch.py:10:0
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	s_branch .LBB0_0
	.loc	1 0 0 is_stmt 0                 ; :0:0
.Ltmp0:
	.p2align	8
; %bb.9:
.LBB0_0:
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
.Ltmp1:
	.file	2 "/root/.venvs/triton-amd/lib/python3.12/site-packages/triton/language" "standard.py"
	.loc	2 43 13 is_stmt 1               ; standard.py:43:13 @[ 06_global_prefetch.py:50:17 ]
	s_add_i32 s0, s15, 0x7f
	.loc	2 43 12 is_stmt 0               ; standard.py:43:12 @[ 06_global_prefetch.py:50:17 ]
	s_ashr_i32 s1, s0, 31
	s_lshr_b32 s1, s1, 25
	s_add_i32 s0, s0, s1
	s_ashr_i32 s0, s0, 7
.Ltmp2:
	.loc	1 52 13 is_stmt 1               ; 06_global_prefetch.py:52:13
	s_abs_i32 s1, s0
	v_cvt_f32_u32_e32 v1, s1
	s_sub_i32 s7, 0, s1
	s_abs_i32 s6, s16
	.loc	1 144 15                        ; 06_global_prefetch.py:144:15
	v_readfirstlane_b32 s3, v0
	.loc	1 52 13                         ; 06_global_prefetch.py:52:13
	v_rcp_f32_e32 v1, v1
	.loc	1 148 5                         ; 06_global_prefetch.py:148:5
	s_bfe_u32 s27, s3, 0x20006
	.loc	1 52 13                         ; 06_global_prefetch.py:52:13
	s_xor_b32 s3, s16, s0
	s_ashr_i32 s3, s3, 31
	v_mul_f32_e32 v1, 0x4f7ffffe, v1
	v_cvt_u32_f32_e32 v1, v1
	s_load_dwordx2 s[24:25], s[4:5], 0x20
	s_load_dword s2, s[4:5], 0x28
	.loc	1 70 15                         ; 06_global_prefetch.py:70:15
	v_and_b32_e32 v65, 15, v0
	v_lshlrev_b32_e32 v9, 1, v65
	.loc	1 52 13                         ; 06_global_prefetch.py:52:13
	v_readfirstlane_b32 s17, v1
	s_mul_i32 s7, s7, s17
	s_mul_hi_u32 s7, s17, s7
	s_add_i32 s17, s17, s7
	s_mul_hi_u32 s7, s6, s17
	s_mul_i32 s17, s7, s1
	s_sub_i32 s6, s6, s17
	s_add_i32 s17, s7, 1
	s_sub_i32 s18, s6, s1
	s_cmp_ge_u32 s6, s1
	s_cselect_b32 s7, s17, s7
	s_cselect_b32 s6, s18, s6
	s_add_i32 s17, s7, 1
	s_cmp_ge_u32 s6, s1
	s_cselect_b32 s1, s17, s7
	s_xor_b32 s1, s1, s3
	s_sub_i32 s1, s1, s3
	.loc	1 53 13                         ; 06_global_prefetch.py:53:13
	s_mul_i32 s0, s1, s0
	.loc	1 75 22                         ; 06_global_prefetch.py:75:22
	s_lshl_b32 s7, s1, 7
	.loc	1 53 13                         ; 06_global_prefetch.py:53:13
	s_sub_i32 s3, s16, s0
	.loc	1 75 22                         ; 06_global_prefetch.py:75:22
	s_waitcnt lgkmcnt(0)
	s_mul_i32 s0, s7, s25
	.loc	1 75 14 is_stmt 0               ; 06_global_prefetch.py:75:14
	s_ashr_i32 s1, s0, 31
	.loc	1 69 15 is_stmt 1               ; 06_global_prefetch.py:69:15
	s_lshl_b32 s26, s27, 6
	.loc	1 75 14                         ; 06_global_prefetch.py:75:14
	s_lshl_b64 s[20:21], s[0:1], 1
	s_add_u32 s16, s8, s20
	s_addc_u32 s17, s9, s21
	.loc	1 76 22                         ; 06_global_prefetch.py:76:22
	s_lshl_b32 s6, s3, 7
	.loc	1 69 15                         ; 06_global_prefetch.py:69:15
	v_and_or_b32 v64, v0, 63, s26
	.loc	1 76 22                         ; 06_global_prefetch.py:76:22
	s_mul_i32 s0, s6, s2
	.loc	1 69 15                         ; 06_global_prefetch.py:69:15
	v_lshrrev_b32_e32 v1, 4, v64
	.loc	1 76 14                         ; 06_global_prefetch.py:76:14
	s_ashr_i32 s1, s0, 31
	.loc	1 69 15                         ; 06_global_prefetch.py:69:15
	v_or_b32_e32 v2, 16, v1
	v_or_b32_e32 v3, 32, v1
	v_or_b32_e32 v4, 48, v1
	v_or_b32_e32 v5, 64, v1
	v_or_b32_e32 v6, 0x50, v1
	v_or_b32_e32 v7, 0x60, v1
	v_or_b32_e32 v8, 0x70, v1
	.loc	1 76 14                         ; 06_global_prefetch.py:76:14
	s_lshl_b64 s[22:23], s[0:1], 1
	s_add_u32 s0, s10, s22
	.loc	1 78 17                         ; 06_global_prefetch.py:78:17
	v_mul_lo_u32 v10, v1, s25
	v_mul_lo_u32 v11, v2, s25
	v_mul_lo_u32 v12, v3, s25
	v_mul_lo_u32 v13, v4, s25
	v_mul_lo_u32 v14, v5, s25
	v_mul_lo_u32 v15, v6, s25
	v_mul_lo_u32 v16, v7, s25
	v_mul_lo_u32 v17, v8, s25
	.loc	1 100 5                         ; 06_global_prefetch.py:100:5
	s_mul_i32 s25, s27, 0x110
	.loc	1 76 14                         ; 06_global_prefetch.py:76:14
	s_addc_u32 s1, s11, s23
	.loc	1 100 5                         ; 06_global_prefetch.py:100:5
	s_and_b32 s17, s17, 0xffff
	s_mov_b32 s19, 0x27000
	s_mov_b32 s18, 0x7ffffffe
	v_add_lshl_u32 v69, v10, v9, 1
	s_mov_b32 m0, s25
	v_add_lshl_u32 v70, v11, v9, 1
	buffer_load_dword v69, s[16:19], 0 offen lds
	s_add_i32 m0, s25, 0x440
	v_add_lshl_u32 v71, v12, v9, 1
	buffer_load_dword v70, s[16:19], 0 offen lds
	s_add_i32 m0, s25, 0x880
	v_add_lshl_u32 v72, v13, v9, 1
	buffer_load_dword v71, s[16:19], 0 offen lds
	s_add_i32 m0, s25, 0xcc0
	v_add_lshl_u32 v73, v14, v9, 1
	buffer_load_dword v72, s[16:19], 0 offen lds
	s_add_i32 m0, s25, 0x1100
	v_add_lshl_u32 v74, v15, v9, 1
	buffer_load_dword v73, s[16:19], 0 offen lds
	s_add_i32 m0, s25, 0x1540
	v_add_lshl_u32 v75, v16, v9, 1
	buffer_load_dword v74, s[16:19], 0 offen lds
	s_add_i32 m0, s25, 0x1980
	.loc	1 79 48                         ; 06_global_prefetch.py:79:48
	v_mul_lo_u32 v1, v1, s2
	.loc	1 100 5                         ; 06_global_prefetch.py:100:5
	buffer_load_dword v75, s[16:19], 0 offen lds
	s_add_i32 m0, s25, 0x1dc0
	v_add_lshl_u32 v76, v17, v9, 1
	.loc	1 79 48                         ; 06_global_prefetch.py:79:48
	v_mul_lo_u32 v2, v2, s2
	v_mul_lo_u32 v3, v3, s2
	v_mul_lo_u32 v4, v4, s2
	v_mul_lo_u32 v5, v5, s2
	v_mul_lo_u32 v6, v6, s2
	v_mul_lo_u32 v7, v7, s2
	v_mul_lo_u32 v8, v8, s2
	.loc	1 100 5                         ; 06_global_prefetch.py:100:5
	buffer_load_dword v76, s[16:19], 0 offen lds
	.loc	1 101 5                         ; 06_global_prefetch.py:101:5
	s_and_b32 s1, s1, 0xffff
	s_mov_b32 s2, s18
	s_mov_b32 s3, s19
	s_add_i32 m0, s25, 0x43f0
	v_add_lshl_u32 v77, v1, v9, 1
	buffer_load_dword v77, s[0:3], 0 offen lds
	s_add_i32 m0, s25, 0x4830
	v_add_lshl_u32 v78, v2, v9, 1
	buffer_load_dword v78, s[0:3], 0 offen lds
	s_add_i32 m0, s25, 0x4c70
	v_add_lshl_u32 v79, v3, v9, 1
	buffer_load_dword v79, s[0:3], 0 offen lds
	s_add_i32 m0, s25, 0x50b0
	v_add_lshl_u32 v80, v4, v9, 1
	buffer_load_dword v80, s[0:3], 0 offen lds
	s_add_i32 m0, s25, 0x54f0
	v_add_lshl_u32 v81, v5, v9, 1
	buffer_load_dword v81, s[0:3], 0 offen lds
	s_add_i32 m0, s25, 0x5930
	v_add_lshl_u32 v82, v6, v9, 1
	buffer_load_dword v82, s[0:3], 0 offen lds
	s_add_i32 m0, s25, 0x5d70
	v_add_lshl_u32 v83, v7, v9, 1
	buffer_load_dword v83, s[0:3], 0 offen lds
	s_add_i32 m0, s25, 0x61b0
	v_add_lshl_u32 v84, v8, v9, 1
	buffer_load_dword v84, s[0:3], 0 offen lds
.Ltmp3:
	.loc	2 43 13                         ; standard.py:43:13 @[ 06_global_prefetch.py:95:15 ]
	s_add_i32 s0, s24, 31
	.loc	2 43 12 is_stmt 0               ; standard.py:43:12 @[ 06_global_prefetch.py:95:15 ]
	s_ashr_i32 s1, s0, 31
	s_lshr_b32 s1, s1, 27
	s_add_i32 s1, s0, s1
	s_ashr_i32 s16, s1, 5
	v_lshlrev_b32_e32 v1, 6, v65
	v_and_b32_e32 v0, 48, v0
.Ltmp4:
	.loc	1 106 5 is_stmt 1               ; 06_global_prefetch.py:106:5
	s_cmp_gt_i32 s0, 63
	v_or_b32_e32 v66, v1, v0
	; asyncmark
	s_cbranch_scc1 .LBB0_2
; %bb.1:                                ; %.._crit_edge_crit_edge
	.loc	1 136 9                         ; 06_global_prefetch.py:136:9
	s_lshl_b32 s0, s27, 10
	s_and_b32 s0, s0, 0x400
	v_or_b32_e32 v67, s0, v66
	v_lshrrev_b32_e32 v0, 4, v67
	v_and_b32_e32 v68, 0x70, v0
	s_mov_b64 s[0:1], 0
	s_branch .LBB0_3
.LBB0_2:
	.loc	1 0 9 is_stmt 0                 ; 06_global_prefetch.py:0:9
	s_mov_b64 s[0:1], -1
                                        ; implicit-def: $vgpr67
                                        ; implicit-def: $vgpr68
.LBB0_3:                                ; %Flow72
	s_add_i32 s16, s16, -1
	s_and_b64 s[0:1], s[0:1], exec
	s_cselect_b32 s0, 1, 0
	s_cmp_lg_u32 s0, 1
	s_cbranch_scc1 .LBB0_6
; %bb.4:                                ; %.lr.ph
	s_lshl_b32 s0, s27, 9
	s_and_b32 s0, s0, 0x400
	v_or_b32_e32 v0, s0, v66
	s_lshl_b32 s0, s27, 10
	s_and_b32 s0, s0, 0x400
	.loc	1 106 5 is_stmt 1               ; 06_global_prefetch.py:106:5
	s_max_i32 s18, s16, 1
	v_or_b32_e32 v67, s0, v66
	s_add_u32 s0, s10, s22
	s_addc_u32 s1, s11, s23
	s_add_u32 s10, s0, 64
	v_lshrrev_b32_e32 v1, 4, v0
	s_addc_u32 s11, s1, 0
	v_and_b32_e32 v1, 0x70, v1
	s_add_u32 s0, s8, s20
	v_add3_u32 v85, 0, v0, v1
	v_lshrrev_b32_e32 v0, 4, v67
	s_addc_u32 s1, s9, s21
	v_and_b32_e32 v68, 0x70, v0
	s_add_u32 s8, s0, 64
	v_mov_b32_e32 v44, 0
	s_mov_b32 s17, 0
	s_addc_u32 s9, s1, 0
	s_mov_b32 s3, 0x27000
	s_mov_b32 s2, 0x7ffffffe
	v_mov_b32_e32 v45, v44
	v_mov_b32_e32 v46, v44
	v_mov_b32_e32 v47, v44
	v_mov_b32_e32 v48, v44
	v_mov_b32_e32 v49, v44
	v_mov_b32_e32 v50, v44
	v_mov_b32_e32 v51, v44
	v_mov_b32_e32 v52, v44
	v_mov_b32_e32 v53, v44
	v_mov_b32_e32 v54, v44
	v_mov_b32_e32 v55, v44
	v_mov_b32_e32 v40, v44
	v_mov_b32_e32 v41, v44
	v_mov_b32_e32 v42, v44
	v_mov_b32_e32 v43, v44
	v_mov_b32_e32 v60, v44
	v_mov_b32_e32 v61, v44
	v_mov_b32_e32 v62, v44
	v_mov_b32_e32 v63, v44
	v_mov_b32_e32 v36, v44
	v_mov_b32_e32 v37, v44
	v_mov_b32_e32 v38, v44
	v_mov_b32_e32 v39, v44
	v_mov_b32_e32 v32, v44
	v_mov_b32_e32 v33, v44
	v_mov_b32_e32 v34, v44
	v_mov_b32_e32 v35, v44
	v_mov_b32_e32 v28, v44
	v_mov_b32_e32 v29, v44
	v_mov_b32_e32 v30, v44
	v_mov_b32_e32 v31, v44
	v_mov_b32_e32 v24, v44
	v_mov_b32_e32 v25, v44
	v_mov_b32_e32 v26, v44
	v_mov_b32_e32 v27, v44
	v_mov_b32_e32 v20, v44
	v_mov_b32_e32 v21, v44
	v_mov_b32_e32 v22, v44
	v_mov_b32_e32 v23, v44
	v_mov_b32_e32 v16, v44
	v_mov_b32_e32 v17, v44
	v_mov_b32_e32 v18, v44
	v_mov_b32_e32 v19, v44
	v_mov_b32_e32 v8, v44
	v_mov_b32_e32 v9, v44
	v_mov_b32_e32 v10, v44
	v_mov_b32_e32 v11, v44
	v_mov_b32_e32 v12, v44
	v_mov_b32_e32 v13, v44
	v_mov_b32_e32 v14, v44
	v_mov_b32_e32 v15, v44
	v_mov_b32_e32 v4, v44
	v_mov_b32_e32 v5, v44
	v_mov_b32_e32 v6, v44
	v_mov_b32_e32 v7, v44
	v_mov_b32_e32 v0, v44
	v_mov_b32_e32 v1, v44
	v_mov_b32_e32 v2, v44
	v_mov_b32_e32 v3, v44
	v_mov_b32_e32 v56, v44
	v_mov_b32_e32 v57, v44
	v_mov_b32_e32 v58, v44
	v_mov_b32_e32 v59, v44
	v_add3_u32 v86, 0, v67, v68
.LBB0_5:                                ; =>This Inner Loop Header: Depth=1
	.loc	1 113 17                        ; 06_global_prefetch.py:113:17
	s_and_b32 s19, s17, 1
	.loc	1 116 55                        ; 06_global_prefetch.py:116:55
	s_lshl_b32 s0, s19, 12
	s_xor_b32 s0, s0, 0x1000
	s_lshr_b32 s1, s0, 4
	s_or_b32 s1, s1, s0
	.loc	1 116 9 is_stmt 0               ; 06_global_prefetch.py:116:9
	s_lshl1_add_u32 s20, s1, s25
	s_mov_b32 m0, s20
	s_and_b32 s1, s9, 0xffff
	s_mov_b32 s0, s8
	s_barrier
	buffer_load_dword v69, s[0:3], 0 offen lds
	s_add_i32 m0, s20, 0x440
	.loc	1 123 13 is_stmt 1              ; 06_global_prefetch.py:123:13
	s_mulk_i32 s19, 0x2200
	.loc	1 116 9                         ; 06_global_prefetch.py:116:9
	buffer_load_dword v70, s[0:3], 0 offen lds
	s_add_i32 m0, s20, 0x880
	.loc	1 124 13                        ; 06_global_prefetch.py:124:13
	v_add_u32_e32 v87, s19, v86
	.loc	1 116 9                         ; 06_global_prefetch.py:116:9
	buffer_load_dword v71, s[0:3], 0 offen lds
	s_add_i32 m0, s20, 0xcc0
	.loc	1 106 5                         ; 06_global_prefetch.py:106:5
	s_add_i32 s17, s17, 1
	.loc	1 116 9                         ; 06_global_prefetch.py:116:9
	buffer_load_dword v72, s[0:3], 0 offen lds
	s_add_i32 m0, s20, 0x1100
	s_nop 0
	buffer_load_dword v73, s[0:3], 0 offen lds
	s_add_i32 m0, s20, 0x1540
	s_nop 0
	buffer_load_dword v74, s[0:3], 0 offen lds
	s_add_i32 m0, s20, 0x1980
	s_nop 0
	buffer_load_dword v75, s[0:3], 0 offen lds
	s_add_i32 m0, s20, 0x1dc0
	s_nop 0
	buffer_load_dword v76, s[0:3], 0 offen lds
	.loc	1 117 9                         ; 06_global_prefetch.py:117:9
	s_and_b32 s1, s11, 0xffff
	s_mov_b32 s0, s10
	s_add_i32 m0, s20, 0x43f0
	s_nop 0
	buffer_load_dword v77, s[0:3], 0 offen lds
	s_add_i32 m0, s20, 0x4830
	s_nop 0
	buffer_load_dword v78, s[0:3], 0 offen lds
	s_add_i32 m0, s20, 0x4c70
	s_nop 0
	buffer_load_dword v79, s[0:3], 0 offen lds
	s_add_i32 m0, s20, 0x50b0
	s_nop 0
	buffer_load_dword v80, s[0:3], 0 offen lds
	s_add_i32 m0, s20, 0x54f0
	s_nop 0
	buffer_load_dword v81, s[0:3], 0 offen lds
	s_add_i32 m0, s20, 0x5930
	s_nop 0
	buffer_load_dword v82, s[0:3], 0 offen lds
	s_add_i32 m0, s20, 0x5d70
	s_nop 0
	buffer_load_dword v83, s[0:3], 0 offen lds
	s_add_i32 m0, s20, 0x61b0
	.loc	1 106 5                         ; 06_global_prefetch.py:106:5
	s_add_u32 s10, s10, 64
	.loc	1 117 9                         ; 06_global_prefetch.py:117:9
	buffer_load_dword v84, s[0:3], 0 offen lds
	; asyncmark
	; wait_asyncmark(1)
	.loc	1 121 9                         ; 06_global_prefetch.py:121:9
	s_waitcnt vmcnt(16)
	s_barrier
	.loc	1 124 13                        ; 06_global_prefetch.py:124:13
	ds_read_b128 v[88:91], v87 offset:17392
	ds_read_b128 v[92:95], v87 offset:19568
	ds_read_b128 v[96:99], v87 offset:21744
	ds_read_b128 v[100:103], v87 offset:23920
	.loc	1 123 13                        ; 06_global_prefetch.py:123:13
	v_add_u32_e32 v87, s19, v85
	ds_read_b128 v[104:107], v87
	ds_read_b128 v[108:111], v87 offset:2176
	ds_read_b128 v[112:115], v87 offset:4352
	ds_read_b128 v[116:119], v87 offset:6528
	.loc	1 126 15                        ; 06_global_prefetch.py:126:15
	s_waitcnt lgkmcnt(3)
	v_mfma_f32_16x16x16_f16 v[44:47], v[88:89], v[104:105], v[44:47]
	.loc	1 106 5                         ; 06_global_prefetch.py:106:5
	s_addc_u32 s11, s11, 0
	s_add_u32 s8, s8, 64
	s_addc_u32 s9, s9, 0
	.loc	1 126 15                        ; 06_global_prefetch.py:126:15
	s_waitcnt lgkmcnt(1)
	v_mfma_f32_16x16x16_f16 v[20:23], v[92:93], v[112:113], v[20:23]
	.loc	1 106 5                         ; 06_global_prefetch.py:106:5
	s_cmp_lg_u32 s18, s17
	.loc	1 126 15                        ; 06_global_prefetch.py:126:15
	s_waitcnt lgkmcnt(0)
	v_mfma_f32_16x16x16_f16 v[4:7], v[92:93], v[116:117], v[4:7]
	v_mfma_f32_16x16x16_f16 v[0:3], v[96:97], v[116:117], v[0:3]
	v_mfma_f32_16x16x16_f16 v[56:59], v[100:101], v[116:117], v[56:59]
	v_mfma_f32_16x16x16_f16 v[16:19], v[96:97], v[112:113], v[16:19]
	v_mfma_f32_16x16x16_f16 v[8:11], v[100:101], v[112:113], v[8:11]
	v_mfma_f32_16x16x16_f16 v[24:27], v[88:89], v[112:113], v[24:27]
	v_mfma_f32_16x16x16_f16 v[36:39], v[92:93], v[108:109], v[36:39]
	v_mfma_f32_16x16x16_f16 v[32:35], v[96:97], v[108:109], v[32:35]
	v_mfma_f32_16x16x16_f16 v[28:31], v[100:101], v[108:109], v[28:31]
	v_mfma_f32_16x16x16_f16 v[48:51], v[92:93], v[104:105], v[48:51]
	v_mfma_f32_16x16x16_f16 v[12:15], v[88:89], v[116:117], v[12:15]
	v_mfma_f32_16x16x16_f16 v[52:55], v[96:97], v[104:105], v[52:55]
	v_mfma_f32_16x16x16_f16 v[40:43], v[100:101], v[104:105], v[40:43]
	v_mfma_f32_16x16x16_f16 v[60:63], v[88:89], v[108:109], v[60:63]
	v_mfma_f32_16x16x16_f16 v[44:47], v[90:91], v[106:107], v[44:47]
	v_mfma_f32_16x16x16_f16 v[20:23], v[94:95], v[114:115], v[20:23]
	v_mfma_f32_16x16x16_f16 v[4:7], v[94:95], v[118:119], v[4:7]
	v_mfma_f32_16x16x16_f16 v[0:3], v[98:99], v[118:119], v[0:3]
	v_mfma_f32_16x16x16_f16 v[16:19], v[98:99], v[114:115], v[16:19]
	v_mfma_f32_16x16x16_f16 v[8:11], v[102:103], v[114:115], v[8:11]
	v_mfma_f32_16x16x16_f16 v[24:27], v[90:91], v[114:115], v[24:27]
	v_mfma_f32_16x16x16_f16 v[36:39], v[94:95], v[110:111], v[36:39]
	v_mfma_f32_16x16x16_f16 v[32:35], v[98:99], v[110:111], v[32:35]
	v_mfma_f32_16x16x16_f16 v[28:31], v[102:103], v[110:111], v[28:31]
	v_mfma_f32_16x16x16_f16 v[48:51], v[94:95], v[106:107], v[48:51]
	v_mfma_f32_16x16x16_f16 v[12:15], v[90:91], v[118:119], v[12:15]
	v_mfma_f32_16x16x16_f16 v[52:55], v[98:99], v[106:107], v[52:55]
	v_mfma_f32_16x16x16_f16 v[40:43], v[102:103], v[106:107], v[40:43]
	v_mfma_f32_16x16x16_f16 v[60:63], v[90:91], v[110:111], v[60:63]
	v_mfma_f32_16x16x16_f16 v[56:59], v[102:103], v[118:119], v[56:59]
	.loc	1 106 5                         ; 06_global_prefetch.py:106:5
	s_cbranch_scc1 .LBB0_5
	s_branch .LBB0_7
.LBB0_6:
	.loc	1 0 5 is_stmt 0                 ; 06_global_prefetch.py:0:5
	v_mov_b32_e32 v59, 0
	v_mov_b32_e32 v58, v59
	v_mov_b32_e32 v57, v59
	v_mov_b32_e32 v56, v59
	v_mov_b32_e32 v3, v59
	v_mov_b32_e32 v2, v59
	v_mov_b32_e32 v1, v59
	v_mov_b32_e32 v0, v59
	v_mov_b32_e32 v7, v59
	v_mov_b32_e32 v6, v59
	v_mov_b32_e32 v5, v59
	v_mov_b32_e32 v4, v59
	v_mov_b32_e32 v15, v59
	v_mov_b32_e32 v14, v59
	v_mov_b32_e32 v13, v59
	v_mov_b32_e32 v12, v59
	v_mov_b32_e32 v11, v59
	v_mov_b32_e32 v10, v59
	v_mov_b32_e32 v9, v59
	v_mov_b32_e32 v8, v59
	v_mov_b32_e32 v19, v59
	v_mov_b32_e32 v18, v59
	v_mov_b32_e32 v17, v59
	v_mov_b32_e32 v16, v59
	v_mov_b32_e32 v23, v59
	v_mov_b32_e32 v22, v59
	v_mov_b32_e32 v21, v59
	v_mov_b32_e32 v20, v59
	v_mov_b32_e32 v27, v59
	v_mov_b32_e32 v26, v59
	v_mov_b32_e32 v25, v59
	v_mov_b32_e32 v24, v59
	v_mov_b32_e32 v31, v59
	v_mov_b32_e32 v30, v59
	v_mov_b32_e32 v29, v59
	v_mov_b32_e32 v28, v59
	v_mov_b32_e32 v35, v59
	v_mov_b32_e32 v34, v59
	v_mov_b32_e32 v33, v59
	v_mov_b32_e32 v32, v59
	v_mov_b32_e32 v39, v59
	v_mov_b32_e32 v38, v59
	v_mov_b32_e32 v37, v59
	v_mov_b32_e32 v36, v59
	v_mov_b32_e32 v63, v59
	v_mov_b32_e32 v62, v59
	v_mov_b32_e32 v61, v59
	v_mov_b32_e32 v60, v59
	v_mov_b32_e32 v43, v59
	v_mov_b32_e32 v42, v59
	v_mov_b32_e32 v41, v59
	v_mov_b32_e32 v40, v59
	v_mov_b32_e32 v55, v59
	v_mov_b32_e32 v54, v59
	v_mov_b32_e32 v53, v59
	v_mov_b32_e32 v52, v59
	v_mov_b32_e32 v51, v59
	v_mov_b32_e32 v50, v59
	v_mov_b32_e32 v49, v59
	v_mov_b32_e32 v48, v59
	v_mov_b32_e32 v47, v59
	v_mov_b32_e32 v46, v59
	v_mov_b32_e32 v45, v59
	v_mov_b32_e32 v44, v59
.LBB0_7:                                ; %Flow73
	.loc	1 134 13 is_stmt 1              ; 06_global_prefetch.py:134:13
	s_lshr_b32 s1, s16, 31
	s_add_i32 s1, s16, s1
	s_and_b32 s1, s1, -2
	s_sub_i32 s1, s16, s1
	.loc	1 135 9                         ; 06_global_prefetch.py:135:9
	s_lshl_b32 s1, s1, 12
	s_lshr_b32 s2, s1, 4
	s_add_i32 s2, s2, s1
	s_and_b32 s1, s26, 0x80
	v_lshl_or_b32 v66, s1, 3, v66
	v_lshrrev_b32_e32 v69, 4, v66
	s_lshl1_add_u32 s2, s2, 0
	v_and_b32_e32 v69, 0x70, v69
	v_add3_u32 v66, s2, v66, v69
	; wait_asyncmark(0)
	.loc	1 133 5                         ; 06_global_prefetch.py:133:5
	s_waitcnt vmcnt(0)
	s_barrier
	.loc	1 135 9                         ; 06_global_prefetch.py:135:9
	ds_read_b128 v[72:75], v66
	ds_read_b128 v[76:79], v66 offset:2176
	ds_read_b128 v[80:83], v66 offset:4352
	ds_read_b128 v[84:87], v66 offset:6528
	.loc	1 136 9                         ; 06_global_prefetch.py:136:9
	v_add3_u32 v66, s2, v67, v68
	ds_read_b128 v[88:91], v66 offset:17392
	ds_read_b128 v[92:95], v66 offset:19568
	ds_read_b128 v[96:99], v66 offset:21744
	ds_read_b128 v[100:103], v66 offset:23920
	.loc	1 138 11                        ; 06_global_prefetch.py:138:11
	s_waitcnt lgkmcnt(3)
	v_mfma_f32_16x16x16_f16 v[44:47], v[88:89], v[72:73], v[44:47]
	s_load_dword s0, s[4:5], 0x2c
	.loc	1 143 15                        ; 06_global_prefetch.py:143:15
	s_lshr_b32 s1, s1, 3
	.loc	1 148 5                         ; 06_global_prefetch.py:148:5
	s_mov_b32 s19, 0x27000
	.loc	1 138 11                        ; 06_global_prefetch.py:138:11
	v_mfma_f32_16x16x16_f16 v[44:47], v[90:91], v[74:75], v[44:47]
	.loc	1 148 5                         ; 06_global_prefetch.py:148:5
	s_mov_b32 s18, 0x7ffffffe
	.loc	1 145 22                        ; 06_global_prefetch.py:145:22
	s_waitcnt lgkmcnt(0)
	s_mul_i32 s2, s7, s0
	.loc	1 145 14 is_stmt 0              ; 06_global_prefetch.py:145:14
	s_ashr_i32 s3, s2, 31
	.loc	1 138 11 is_stmt 1              ; 06_global_prefetch.py:138:11
	v_mfma_f32_16x16x16_f16 v[48:51], v[92:93], v[72:73], v[48:51]
	.loc	1 145 14                        ; 06_global_prefetch.py:145:14
	s_lshl_b64 s[2:3], s[2:3], 1
	.loc	1 139 9                         ; 06_global_prefetch.py:139:9
	s_nop 0
	v_cvt_f16_f32_e32 v66, v44
	v_cvt_f16_f32_e32 v67, v45
	v_cvt_f16_f32_e32 v68, v46
	v_cvt_f16_f32_e32 v69, v47
	.loc	1 138 11                        ; 06_global_prefetch.py:138:11
	v_mfma_f32_16x16x16_f16 v[44:47], v[94:95], v[74:75], v[48:51]
	v_mfma_f32_16x16x16_f16 v[48:51], v[96:97], v[72:73], v[52:55]
	.loc	1 139 9                         ; 06_global_prefetch.py:139:9
	s_nop 5
	v_cvt_f16_f32_e32 v70, v44
	v_cvt_f16_f32_e32 v52, v45
	v_cvt_f16_f32_e32 v53, v46
	v_cvt_f16_f32_e32 v54, v47
	.loc	1 138 11                        ; 06_global_prefetch.py:138:11
	v_mfma_f32_16x16x16_f16 v[44:47], v[98:99], v[74:75], v[48:51]
	v_mfma_f32_16x16x16_f16 v[40:43], v[100:101], v[72:73], v[40:43]
	v_mfma_f32_16x16x16_f16 v[8:11], v[100:101], v[80:81], v[8:11]
	.loc	1 139 9                         ; 06_global_prefetch.py:139:9
	s_nop 4
	v_cvt_f16_f32_e32 v48, v44
	v_cvt_f16_f32_e32 v49, v45
	v_cvt_f16_f32_e32 v50, v46
	.loc	1 138 11                        ; 06_global_prefetch.py:138:11
	v_mfma_f32_16x16x16_f16 v[4:7], v[92:93], v[84:85], v[4:7]
	.loc	1 139 9                         ; 06_global_prefetch.py:139:9
	v_cvt_f16_f32_e32 v51, v47
	.loc	1 138 11                        ; 06_global_prefetch.py:138:11
	v_mfma_f32_16x16x16_f16 v[40:43], v[102:103], v[74:75], v[40:43]
	v_mfma_f32_16x16x16_f16 v[44:47], v[88:89], v[76:77], v[60:63]
	v_mfma_f32_16x16x16_f16 v[8:11], v[102:103], v[82:83], v[8:11]
	.loc	1 139 9                         ; 06_global_prefetch.py:139:9
	s_nop 4
	v_cvt_f16_f32_e32 v55, v40
	v_cvt_f16_f32_e32 v60, v41
	v_cvt_f16_f32_e32 v61, v42
	.loc	1 138 11                        ; 06_global_prefetch.py:138:11
	v_mfma_f32_16x16x16_f16 v[12:15], v[88:89], v[84:85], v[12:15]
	.loc	1 139 9                         ; 06_global_prefetch.py:139:9
	v_cvt_f16_f32_e32 v62, v43
	.loc	1 138 11                        ; 06_global_prefetch.py:138:11
	v_mfma_f32_16x16x16_f16 v[4:7], v[94:95], v[86:87], v[4:7]
	v_mfma_f32_16x16x16_f16 v[0:3], v[96:97], v[84:85], v[0:3]
	v_mfma_f32_16x16x16_f16 v[40:43], v[90:91], v[78:79], v[44:47]
	.loc	1 139 9                         ; 06_global_prefetch.py:139:9
	s_nop 2
	v_cvt_f16_f32_e32 v44, v8
	v_cvt_f16_f32_e32 v45, v9
	v_cvt_f16_f32_e32 v46, v10
	v_cvt_f16_f32_e32 v47, v11
	.loc	1 138 11                        ; 06_global_prefetch.py:138:11
	v_mfma_f32_16x16x16_f16 v[8:11], v[90:91], v[86:87], v[12:15]
	.loc	1 139 9                         ; 06_global_prefetch.py:139:9
	v_cvt_f16_f32_e32 v40, v40
	v_cvt_f16_f32_e32 v41, v41
	v_cvt_f16_f32_e32 v42, v42
	v_cvt_f16_f32_e32 v12, v4
	v_cvt_f16_f32_e32 v13, v5
	v_cvt_f16_f32_e32 v14, v6
	v_cvt_f16_f32_e32 v15, v7
	.loc	1 138 11                        ; 06_global_prefetch.py:138:11
	v_mfma_f32_16x16x16_f16 v[0:3], v[98:99], v[86:87], v[0:3]
	.loc	1 139 9                         ; 06_global_prefetch.py:139:9
	v_cvt_f16_f32_e32 v43, v43
	v_cvt_f16_f32_e32 v8, v8
	v_cvt_f16_f32_e32 v9, v9
	.loc	1 138 11                        ; 06_global_prefetch.py:138:11
	v_mfma_f32_16x16x16_f16 v[4:7], v[100:101], v[84:85], v[56:59]
	.loc	1 139 9                         ; 06_global_prefetch.py:139:9
	v_cvt_f16_f32_e32 v10, v10
	s_nop 1
	v_cvt_f16_f32_e32 v63, v0
	v_cvt_f16_f32_e32 v11, v11
	v_cvt_f16_f32_e32 v56, v1
	v_cvt_f16_f32_e32 v57, v2
	v_cvt_f16_f32_e32 v58, v3
	.loc	1 138 11                        ; 06_global_prefetch.py:138:11
	v_mfma_f32_16x16x16_f16 v[0:3], v[102:103], v[86:87], v[4:7]
	.loc	1 144 15                        ; 06_global_prefetch.py:144:15
	v_lshrrev_b32_e32 v59, 2, v64
	v_and_b32_e32 v59, 28, v59
	v_or_b32_e32 v64, 32, v59
	.loc	1 138 11                        ; 06_global_prefetch.py:138:11
	v_mfma_f32_16x16x16_f16 v[36:39], v[92:93], v[76:77], v[36:39]
	.loc	1 144 15                        ; 06_global_prefetch.py:144:15
	v_or_b32_e32 v71, 0x60, v59
	.loc	1 139 9                         ; 06_global_prefetch.py:139:9
	s_nop 1
	v_cvt_f16_f32_e32 v4, v0
	.loc	1 143 15                        ; 06_global_prefetch.py:143:15
	v_or_b32_e32 v0, s1, v65
	.loc	1 145 14                        ; 06_global_prefetch.py:145:14
	s_add_u32 s1, s12, s2
	s_addc_u32 s4, s13, s3
	s_ashr_i32 s7, s6, 31
	s_lshl_b64 s[2:3], s[6:7], 1
	.loc	1 139 9                         ; 06_global_prefetch.py:139:9
	v_cvt_f16_f32_e32 v5, v1
	.loc	1 143 15                        ; 06_global_prefetch.py:143:15
	v_or_b32_e32 v1, 32, v0
	v_or_b32_e32 v6, 64, v0
	v_or_b32_e32 v7, 0x60, v0
	.loc	1 144 15                        ; 06_global_prefetch.py:144:15
	v_or_b32_e32 v65, 64, v59
	.loc	1 145 14                        ; 06_global_prefetch.py:145:14
	s_add_u32 s16, s1, s2
	.loc	1 146 17                        ; 06_global_prefetch.py:146:17
	v_mul_lo_u32 v72, v0, s0
	.loc	1 147 15                        ; 06_global_prefetch.py:147:15
	v_cmp_gt_i32_e64 s[10:11], s14, v0
	.loc	1 147 40 is_stmt 0              ; 06_global_prefetch.py:147:40
	v_cmp_gt_i32_e64 s[6:7], s15, v59
	.loc	1 145 14 is_stmt 1              ; 06_global_prefetch.py:145:14
	s_addc_u32 s17, s4, s3
	.loc	1 146 17                        ; 06_global_prefetch.py:146:17
	v_mul_lo_u32 v73, v1, s0
	v_mul_lo_u32 v74, v6, s0
	v_mul_lo_u32 v75, v7, s0
	.loc	1 147 15                        ; 06_global_prefetch.py:147:15
	v_cmp_gt_i32_e64 s[12:13], s14, v1
	v_cmp_gt_i32_e64 s[8:9], s14, v6
	v_cmp_gt_i32_e32 vcc, s14, v7
	.loc	1 147 40 is_stmt 0              ; 06_global_prefetch.py:147:40
	v_cmp_gt_i32_e64 s[4:5], s15, v64
	v_cmp_gt_i32_e64 s[2:3], s15, v65
	v_cmp_gt_i32_e64 s[0:1], s15, v71
	.loc	1 148 5 is_stmt 1               ; 06_global_prefetch.py:148:5
	v_add_lshl_u32 v6, v72, v59, 1
	v_bfrev_b32_e32 v7, 1
	.loc	1 147 14                        ; 06_global_prefetch.py:147:14
	s_and_b64 s[14:15], s[10:11], s[6:7]
	.loc	1 138 11                        ; 06_global_prefetch.py:138:11
	v_mfma_f32_16x16x16_f16 v[32:35], v[96:97], v[76:77], v[32:35]
	.loc	1 148 5                         ; 06_global_prefetch.py:148:5
	s_and_b32 s17, s17, 0xffff
	v_pack_b32_f16 v1, v68, v69
	v_pack_b32_f16 v0, v66, v67
	v_cndmask_b32_e64 v6, v7, v6, s[14:15]
	buffer_store_dwordx2 v[0:1], v6, s[16:19], 0 offen
	v_add_lshl_u32 v6, v72, v64, 1
	.loc	1 147 14                        ; 06_global_prefetch.py:147:14
	s_and_b64 s[14:15], s[10:11], s[4:5]
	.loc	1 138 11                        ; 06_global_prefetch.py:138:11
	v_mfma_f32_16x16x16_f16 v[36:39], v[94:95], v[78:79], v[36:39]
	.loc	1 148 5                         ; 06_global_prefetch.py:148:5
	v_pack_b32_f16 v1, v53, v54
	v_pack_b32_f16 v0, v70, v52
	v_cndmask_b32_e64 v6, v7, v6, s[14:15]
	.loc	1 138 11                        ; 06_global_prefetch.py:138:11
	v_mfma_f32_16x16x16_f16 v[28:31], v[100:101], v[76:77], v[28:31]
	.loc	1 148 5                         ; 06_global_prefetch.py:148:5
	buffer_store_dwordx2 v[0:1], v6, s[16:19], 0 offen
	v_add_lshl_u32 v6, v72, v65, 1
	.loc	1 147 14                        ; 06_global_prefetch.py:147:14
	s_and_b64 s[14:15], s[10:11], s[2:3]
	.loc	1 138 11                        ; 06_global_prefetch.py:138:11
	v_mfma_f32_16x16x16_f16 v[32:35], v[98:99], v[78:79], v[32:35]
	.loc	1 148 5                         ; 06_global_prefetch.py:148:5
	v_pack_b32_f16 v1, v50, v51
	v_pack_b32_f16 v0, v48, v49
	v_cndmask_b32_e64 v6, v7, v6, s[14:15]
	.loc	1 138 11                        ; 06_global_prefetch.py:138:11
	v_mfma_f32_16x16x16_f16 v[24:27], v[88:89], v[80:81], v[24:27]
	.loc	1 148 5                         ; 06_global_prefetch.py:148:5
	buffer_store_dwordx2 v[0:1], v6, s[16:19], 0 offen
	v_add_lshl_u32 v6, v72, v71, 1
	.loc	1 147 14                        ; 06_global_prefetch.py:147:14
	s_and_b64 s[10:11], s[10:11], s[0:1]
	.loc	1 139 9                         ; 06_global_prefetch.py:139:9
	v_cvt_f16_f32_e32 v36, v36
	v_cvt_f16_f32_e32 v37, v37
	v_cvt_f16_f32_e32 v38, v38
	v_cvt_f16_f32_e32 v39, v39
	.loc	1 138 11                        ; 06_global_prefetch.py:138:11
	v_mfma_f32_16x16x16_f16 v[28:31], v[102:103], v[78:79], v[28:31]
	.loc	1 148 5                         ; 06_global_prefetch.py:148:5
	v_pack_b32_f16 v1, v61, v62
	v_pack_b32_f16 v0, v55, v60
	v_cndmask_b32_e64 v6, v7, v6, s[10:11]
	.loc	1 138 11                        ; 06_global_prefetch.py:138:11
	v_mfma_f32_16x16x16_f16 v[20:23], v[92:93], v[80:81], v[20:23]
	.loc	1 148 5                         ; 06_global_prefetch.py:148:5
	buffer_store_dwordx2 v[0:1], v6, s[16:19], 0 offen
	v_add_lshl_u32 v6, v73, v59, 1
	.loc	1 147 14                        ; 06_global_prefetch.py:147:14
	s_and_b64 s[10:11], s[6:7], s[12:13]
	.loc	1 139 9                         ; 06_global_prefetch.py:139:9
	v_cvt_f16_f32_e32 v32, v32
	v_cvt_f16_f32_e32 v33, v33
	v_cvt_f16_f32_e32 v34, v34
	v_cvt_f16_f32_e32 v35, v35
	.loc	1 138 11                        ; 06_global_prefetch.py:138:11
	v_mfma_f32_16x16x16_f16 v[24:27], v[90:91], v[82:83], v[24:27]
	.loc	1 148 5                         ; 06_global_prefetch.py:148:5
	v_pack_b32_f16 v1, v42, v43
	v_pack_b32_f16 v0, v40, v41
	v_cndmask_b32_e64 v6, v7, v6, s[10:11]
	.loc	1 138 11                        ; 06_global_prefetch.py:138:11
	v_mfma_f32_16x16x16_f16 v[16:19], v[96:97], v[80:81], v[16:19]
	.loc	1 148 5                         ; 06_global_prefetch.py:148:5
	buffer_store_dwordx2 v[0:1], v6, s[16:19], 0 offen
	v_add_lshl_u32 v6, v73, v64, 1
	.loc	1 147 14                        ; 06_global_prefetch.py:147:14
	s_and_b64 s[10:11], s[12:13], s[4:5]
	.loc	1 139 9                         ; 06_global_prefetch.py:139:9
	v_cvt_f16_f32_e32 v28, v28
	v_cvt_f16_f32_e32 v29, v29
	v_cvt_f16_f32_e32 v30, v30
	v_cvt_f16_f32_e32 v31, v31
	.loc	1 138 11                        ; 06_global_prefetch.py:138:11
	v_mfma_f32_16x16x16_f16 v[20:23], v[94:95], v[82:83], v[20:23]
	.loc	1 148 5                         ; 06_global_prefetch.py:148:5
	v_pack_b32_f16 v1, v38, v39
	v_pack_b32_f16 v0, v36, v37
	v_cndmask_b32_e64 v6, v7, v6, s[10:11]
	buffer_store_dwordx2 v[0:1], v6, s[16:19], 0 offen
	v_add_lshl_u32 v6, v73, v65, 1
	.loc	1 147 14                        ; 06_global_prefetch.py:147:14
	s_and_b64 s[10:11], s[12:13], s[2:3]
	.loc	1 139 9                         ; 06_global_prefetch.py:139:9
	v_cvt_f16_f32_e32 v24, v24
	v_cvt_f16_f32_e32 v25, v25
	v_cvt_f16_f32_e32 v26, v26
	v_cvt_f16_f32_e32 v27, v27
	.loc	1 138 11                        ; 06_global_prefetch.py:138:11
	v_mfma_f32_16x16x16_f16 v[16:19], v[98:99], v[82:83], v[16:19]
	.loc	1 148 5                         ; 06_global_prefetch.py:148:5
	v_pack_b32_f16 v1, v34, v35
	v_pack_b32_f16 v0, v32, v33
	v_cndmask_b32_e64 v6, v7, v6, s[10:11]
	buffer_store_dwordx2 v[0:1], v6, s[16:19], 0 offen
	v_add_lshl_u32 v6, v73, v71, 1
	.loc	1 147 14                        ; 06_global_prefetch.py:147:14
	s_and_b64 s[10:11], s[12:13], s[0:1]
	.loc	1 139 9                         ; 06_global_prefetch.py:139:9
	v_cvt_f16_f32_e32 v20, v20
	v_cvt_f16_f32_e32 v21, v21
	v_cvt_f16_f32_e32 v22, v22
	v_cvt_f16_f32_e32 v23, v23
	.loc	1 148 5                         ; 06_global_prefetch.py:148:5
	v_pack_b32_f16 v1, v30, v31
	v_pack_b32_f16 v0, v28, v29
	v_cndmask_b32_e64 v6, v7, v6, s[10:11]
	buffer_store_dwordx2 v[0:1], v6, s[16:19], 0 offen
	v_add_lshl_u32 v6, v74, v59, 1
	.loc	1 147 14                        ; 06_global_prefetch.py:147:14
	s_and_b64 s[10:11], s[6:7], s[8:9]
	.loc	1 139 9                         ; 06_global_prefetch.py:139:9
	v_cvt_f16_f32_e32 v16, v16
	v_cvt_f16_f32_e32 v17, v17
	v_cvt_f16_f32_e32 v18, v18
	v_cvt_f16_f32_e32 v19, v19
	.loc	1 148 5                         ; 06_global_prefetch.py:148:5
	v_pack_b32_f16 v1, v26, v27
	v_pack_b32_f16 v0, v24, v25
	v_cndmask_b32_e64 v6, v7, v6, s[10:11]
	buffer_store_dwordx2 v[0:1], v6, s[16:19], 0 offen
	v_add_lshl_u32 v6, v74, v64, 1
	.loc	1 147 14                        ; 06_global_prefetch.py:147:14
	s_and_b64 s[10:11], s[8:9], s[4:5]
	.loc	1 148 5                         ; 06_global_prefetch.py:148:5
	v_pack_b32_f16 v1, v22, v23
	v_pack_b32_f16 v0, v20, v21
	v_cndmask_b32_e64 v6, v7, v6, s[10:11]
	buffer_store_dwordx2 v[0:1], v6, s[16:19], 0 offen
	v_add_lshl_u32 v6, v74, v65, 1
	.loc	1 147 14                        ; 06_global_prefetch.py:147:14
	s_and_b64 s[10:11], s[8:9], s[2:3]
	.loc	1 148 5                         ; 06_global_prefetch.py:148:5
	v_pack_b32_f16 v1, v18, v19
	v_pack_b32_f16 v0, v16, v17
	v_cndmask_b32_e64 v6, v7, v6, s[10:11]
	buffer_store_dwordx2 v[0:1], v6, s[16:19], 0 offen
	v_add_lshl_u32 v6, v74, v71, 1
	.loc	1 147 14                        ; 06_global_prefetch.py:147:14
	s_and_b64 s[8:9], s[8:9], s[0:1]
	.loc	1 148 5                         ; 06_global_prefetch.py:148:5
	v_pack_b32_f16 v1, v46, v47
	v_pack_b32_f16 v0, v44, v45
	v_cndmask_b32_e64 v6, v7, v6, s[8:9]
	buffer_store_dwordx2 v[0:1], v6, s[16:19], 0 offen
	v_add_lshl_u32 v6, v75, v59, 1
	.loc	1 147 14                        ; 06_global_prefetch.py:147:14
	s_and_b64 s[6:7], s[6:7], vcc
	.loc	1 148 5                         ; 06_global_prefetch.py:148:5
	v_pack_b32_f16 v1, v10, v11
	v_pack_b32_f16 v0, v8, v9
	v_cndmask_b32_e64 v6, v7, v6, s[6:7]
	.loc	1 139 9                         ; 06_global_prefetch.py:139:9
	v_cvt_f16_f32_e32 v2, v2
	v_cvt_f16_f32_e32 v3, v3
	.loc	1 148 5                         ; 06_global_prefetch.py:148:5
	buffer_store_dwordx2 v[0:1], v6, s[16:19], 0 offen
	v_add_lshl_u32 v6, v75, v64, 1
	.loc	1 147 14                        ; 06_global_prefetch.py:147:14
	s_and_b64 s[4:5], vcc, s[4:5]
	.loc	1 148 5                         ; 06_global_prefetch.py:148:5
	v_pack_b32_f16 v1, v14, v15
	v_pack_b32_f16 v0, v12, v13
	v_cndmask_b32_e64 v6, v7, v6, s[4:5]
	buffer_store_dwordx2 v[0:1], v6, s[16:19], 0 offen
	v_add_lshl_u32 v6, v75, v65, 1
	.loc	1 147 14                        ; 06_global_prefetch.py:147:14
	s_and_b64 s[2:3], vcc, s[2:3]
	.loc	1 148 5                         ; 06_global_prefetch.py:148:5
	v_pack_b32_f16 v1, v57, v58
	v_pack_b32_f16 v0, v63, v56
	v_cndmask_b32_e64 v6, v7, v6, s[2:3]
	buffer_store_dwordx2 v[0:1], v6, s[16:19], 0 offen
	v_pack_b32_f16 v1, v2, v3
	v_add_lshl_u32 v2, v75, v71, 1
	.loc	1 147 14                        ; 06_global_prefetch.py:147:14
	s_and_b64 vcc, vcc, s[0:1]
	.loc	1 148 5                         ; 06_global_prefetch.py:148:5
	v_pack_b32_f16 v0, v4, v5
	v_cndmask_b32_e32 v2, v7, v2, vcc
	buffer_store_dwordx2 v[0:1], v2, s[16:19], 0 offen
	.loc	1 10 1                          ; 06_global_prefetch.py:10:1
	s_endpgm
.Ltmp5:
.Lfunc_end0:
	.size	v4_global_prefetch, .Lfunc_end0-v4_global_prefetch
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel v4_global_prefetch
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 320
		.amdhsa_user_sgpr_count 16
		.amdhsa_user_sgpr_dispatch_ptr 1
		.amdhsa_user_sgpr_queue_ptr 1
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 1
		.amdhsa_user_sgpr_kernarg_preload_length 8
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 1
		.amdhsa_system_sgpr_workgroup_id_z 1
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 2
		.amdhsa_next_free_vgpr 120
		.amdhsa_next_free_sgpr 28
		.amdhsa_accum_offset 120
		.amdhsa_reserve_vcc 1
		.amdhsa_reserve_xnack_mask 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.text
                                        ; -- End function
	.set .Lv4_global_prefetch.num_vgpr, 120
	.set .Lv4_global_prefetch.num_agpr, 0
	.set .Lv4_global_prefetch.numbered_sgpr, 28
	.set .Lv4_global_prefetch.num_named_barrier, 0
	.set .Lv4_global_prefetch.private_seg_size, 0
	.set .Lv4_global_prefetch.uses_vcc, 1
	.set .Lv4_global_prefetch.uses_flat_scratch, 0
	.set .Lv4_global_prefetch.has_dyn_sized_stack, 0
	.set .Lv4_global_prefetch.has_recursion, 0
	.set .Lv4_global_prefetch.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 4184
; TotalNumSgprs: 34
; NumVgprs: 120
; NumAgprs: 0
; TotalNumVgprs: 120
; ScratchSize: 0
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 4
; VGPRBlocks: 14
; NumSGPRsForWavesPerEU: 34
; NumVGPRsForWavesPerEU: 120
; AccumOffset: 120
; Occupancy: 4
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 0
; COMPUTE_PGM_RSRC2:USER_SGPR: 16
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 1
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 2
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 29
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.text
	.p2alignl 6, 3212836864
	.fill 256, 4, 3212836864
	.section	.AMDGPU.gpr_maximums,"",@progbits
	.set amdgpu.max_num_vgpr, 0
	.set amdgpu.max_num_agpr, 0
	.set amdgpu.max_num_sgpr, 0
	.set amdgpu.max_num_named_barrier, 0
	.text
	.section	.debug_abbrev,"",@progbits
	.byte	1                               ; Abbreviation Code
	.byte	17                              ; DW_TAG_compile_unit
	.byte	1                               ; DW_CHILDREN_yes
	.byte	37                              ; DW_AT_producer
	.byte	14                              ; DW_FORM_strp
	.byte	19                              ; DW_AT_language
	.byte	5                               ; DW_FORM_data2
	.byte	3                               ; DW_AT_name
	.byte	14                              ; DW_FORM_strp
	.byte	16                              ; DW_AT_stmt_list
	.byte	23                              ; DW_FORM_sec_offset
	.byte	27                              ; DW_AT_comp_dir
	.byte	14                              ; DW_FORM_strp
	.ascii	"\341\177"                      ; DW_AT_APPLE_optimized
	.byte	25                              ; DW_FORM_flag_present
	.byte	17                              ; DW_AT_low_pc
	.byte	1                               ; DW_FORM_addr
	.byte	18                              ; DW_AT_high_pc
	.byte	6                               ; DW_FORM_data4
	.byte	0                               ; EOM(1)
	.byte	0                               ; EOM(2)
	.byte	2                               ; Abbreviation Code
	.byte	46                              ; DW_TAG_subprogram
	.byte	0                               ; DW_CHILDREN_no
	.byte	3                               ; DW_AT_name
	.byte	14                              ; DW_FORM_strp
	.byte	32                              ; DW_AT_inline
	.byte	11                              ; DW_FORM_data1
	.byte	0                               ; EOM(1)
	.byte	0                               ; EOM(2)
	.byte	3                               ; Abbreviation Code
	.byte	46                              ; DW_TAG_subprogram
	.byte	1                               ; DW_CHILDREN_yes
	.byte	17                              ; DW_AT_low_pc
	.byte	1                               ; DW_FORM_addr
	.byte	18                              ; DW_AT_high_pc
	.byte	6                               ; DW_FORM_data4
	.byte	49                              ; DW_AT_abstract_origin
	.byte	19                              ; DW_FORM_ref4
	.byte	0                               ; EOM(1)
	.byte	0                               ; EOM(2)
	.byte	4                               ; Abbreviation Code
	.byte	29                              ; DW_TAG_inlined_subroutine
	.byte	0                               ; DW_CHILDREN_no
	.byte	49                              ; DW_AT_abstract_origin
	.byte	19                              ; DW_FORM_ref4
	.byte	17                              ; DW_AT_low_pc
	.byte	1                               ; DW_FORM_addr
	.byte	18                              ; DW_AT_high_pc
	.byte	6                               ; DW_FORM_data4
	.byte	88                              ; DW_AT_call_file
	.byte	11                              ; DW_FORM_data1
	.byte	89                              ; DW_AT_call_line
	.byte	11                              ; DW_FORM_data1
	.byte	87                              ; DW_AT_call_column
	.byte	11                              ; DW_FORM_data1
	.byte	0                               ; EOM(1)
	.byte	0                               ; EOM(2)
	.byte	0                               ; EOM(3)
	.section	.debug_info,"",@progbits
.Lcu_begin0:
	.long	.Ldebug_info_end0-.Ldebug_info_start0 ; Length of Unit
.Ldebug_info_start0:
	.short	4                               ; DWARF version number
	.long	.debug_abbrev                   ; Offset Into Abbrev. Section
	.byte	8                               ; Address Size (in bytes)
	.byte	1                               ; Abbrev [1] 0xb:0x60 DW_TAG_compile_unit
	.long	.Linfo_string0                  ; DW_AT_producer
	.short	2                               ; DW_AT_language
	.long	.Linfo_string1                  ; DW_AT_name
	.long	.Lline_table_start0             ; DW_AT_stmt_list
	.long	.Linfo_string2                  ; DW_AT_comp_dir
                                        ; DW_AT_APPLE_optimized
	.quad	.Lfunc_begin0                   ; DW_AT_low_pc
	.long	.Lfunc_end0-.Lfunc_begin0       ; DW_AT_high_pc
	.byte	2                               ; Abbrev [2] 0x2a:0x6 DW_TAG_subprogram
	.long	.Linfo_string3                  ; DW_AT_name
	.byte	1                               ; DW_AT_inline
	.byte	3                               ; Abbrev [3] 0x30:0x3a DW_TAG_subprogram
	.quad	.Lfunc_begin0                   ; DW_AT_low_pc
	.long	.Lfunc_end0-.Lfunc_begin0       ; DW_AT_high_pc
	.long	42                              ; DW_AT_abstract_origin
	.byte	4                               ; Abbrev [4] 0x41:0x14 DW_TAG_inlined_subroutine
	.long	42                              ; DW_AT_abstract_origin
	.quad	.Ltmp1                          ; DW_AT_low_pc
	.long	.Ltmp2-.Ltmp1                   ; DW_AT_high_pc
	.byte	1                               ; DW_AT_call_file
	.byte	50                              ; DW_AT_call_line
	.byte	17                              ; DW_AT_call_column
	.byte	4                               ; Abbrev [4] 0x55:0x14 DW_TAG_inlined_subroutine
	.long	42                              ; DW_AT_abstract_origin
	.quad	.Ltmp3                          ; DW_AT_low_pc
	.long	.Ltmp4-.Ltmp3                   ; DW_AT_high_pc
	.byte	1                               ; DW_AT_call_file
	.byte	95                              ; DW_AT_call_line
	.byte	15                              ; DW_AT_call_column
	.byte	0                               ; End Of Children Mark
	.byte	0                               ; End Of Children Mark
.Ldebug_info_end0:
	.section	.debug_str,"MS",@progbits,1
.Linfo_string0:
	.asciz	"triton"                        ; string offset=0 ; triton
.Linfo_string1:
	.asciz	"06_global_prefetch.py"         ; string offset=7 ; 06_global_prefetch.py
.Linfo_string2:
	.asciz	"/root"                         ; string offset=29 ; /root
.Linfo_string3:
	.asciz	"v4_global_prefetch"            ; string offset=35 ; v4_global_prefetch
	.section	".note.GNU-stack","",@progbits
	.amdgpu_metadata
---
amdhsa.kernels:
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .offset:         24
        .size:           4
        .value_kind:     by_value
      - .offset:         28
        .size:           4
        .value_kind:     by_value
      - .offset:         32
        .size:           4
        .value_kind:     by_value
      - .offset:         36
        .size:           4
        .value_kind:     by_value
      - .offset:         40
        .size:           4
        .value_kind:     by_value
      - .offset:         44
        .size:           4
        .value_kind:     by_value
      - .address_space:  global
        .offset:         48
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         56
        .size:           8
        .value_kind:     global_buffer
      - .offset:         64
        .size:           4
        .value_kind:     hidden_block_count_x
      - .offset:         68
        .size:           4
        .value_kind:     hidden_block_count_y
      - .offset:         72
        .size:           4
        .value_kind:     hidden_block_count_z
      - .offset:         76
        .size:           2
        .value_kind:     hidden_group_size_x
      - .offset:         78
        .size:           2
        .value_kind:     hidden_group_size_y
      - .offset:         80
        .size:           2
        .value_kind:     hidden_group_size_z
      - .offset:         82
        .size:           2
        .value_kind:     hidden_remainder_x
      - .offset:         84
        .size:           2
        .value_kind:     hidden_remainder_y
      - .offset:         86
        .size:           2
        .value_kind:     hidden_remainder_z
      - .offset:         104
        .size:           8
        .value_kind:     hidden_global_offset_x
      - .offset:         112
        .size:           8
        .value_kind:     hidden_global_offset_y
      - .offset:         120
        .size:           8
        .value_kind:     hidden_global_offset_z
      - .offset:         128
        .size:           2
        .value_kind:     hidden_grid_dims
      - .offset:         144
        .size:           8
        .value_kind:     hidden_hostcall_buffer
      - .offset:         152
        .size:           8
        .value_kind:     hidden_multigrid_sync_arg
      - .offset:         160
        .size:           8
        .value_kind:     hidden_heap_v1
      - .offset:         168
        .size:           8
        .value_kind:     hidden_default_queue
      - .offset:         176
        .size:           8
        .value_kind:     hidden_completion_action
      - .offset:         184
        .size:           4
        .value_kind:     hidden_dynamic_lds_size
      - .offset:         264
        .size:           8
        .value_kind:     hidden_queue_ptr
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 320
    .max_flat_workgroup_size: 256
    .name:           v4_global_prefetch
    .private_segment_fixed_size: 0
    .sgpr_count:     34
    .sgpr_spill_count: 0
    .symbol:         v4_global_prefetch.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     120
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   amdgpu9.42-amd-amdhsa-unknown-gfx942
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
	.section	.debug_line,"",@progbits
.Lline_table_start0:
