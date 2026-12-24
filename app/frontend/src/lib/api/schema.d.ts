/**
 * TỆP SINH TỰ ĐỘNG từ app/backend/openapi.json bằng `pnpm gen:api` (openapi-typescript). KHÔNG sửa tay.
 */

export interface paths {
    "/api/v1/admin/audit": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Nhật ký truy cập, mới nhất trước */
        get: operations["audit_api_v1_admin_audit_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/admin/audit/export": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Tải toàn bộ nhật ký truy cập (CSV) */
        get: operations["audit_export_api_v1_admin_audit_export_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/admin/reload-detect-registry": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Đọc lại registry_detect.yaml, kiểm SHA-256 + tự kiểm 1 cửa sổ 96³ rồi tráo Detector (lỗi → giữ bundle cũ) */
        post: operations["reload_detect_registry_api_v1_admin_reload_detect_registry_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/admin/users": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Danh sách tài khoản */
        get: operations["list_users_api_v1_admin_users_get"];
        put?: never;
        /** Tạo tài khoản */
        post: operations["create_user_api_v1_admin_users_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/admin/users/{username}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        /** Khóa / mở khóa tài khoản hoặc đặt lại mật khẩu */
        patch: operations["patch_user_api_v1_admin_users__username__patch"];
        trace?: never;
    };
    "/api/v1/auth/login": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Đăng nhập, đặt cookie phiên HttpOnly */
        post: operations["login_api_v1_auth_login_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/auth/logout": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Đăng xuất */
        post: operations["logout_api_v1_auth_logout_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/auth/me": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Trạng thái đăng nhập (luôn trả 200) */
        get: operations["me_api_v1_auth_me_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/auth/password": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Tự đổi mật khẩu; các phiên khác bị đăng xuất */
        post: operations["change_password_api_v1_auth_password_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/info": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Phiên bản, mô hình đang dùng, cảnh báo mục đích sử dụng */
        get: operations["info_api_v1_info_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/models": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Bundle phân đoạn (registry.yaml) và Detector 3D (registry_detect.yaml) cùng stage */
        get: operations["models_api_v1_models_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/studies": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Tải ảnh CT (DICOM .zip / NIfTI / .mha / .mhd + .raw) hoặc gói kết quả (tự nhận diện) */
        post: operations["create_study_api_v1_studies_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/studies/import-package": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Nạp lại gói kết quả CT + SEG (.zip, 6 bước kiểm tra) */
        post: operations["import_package_api_v1_studies_import_package_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/studies/{study_id}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Thông tin ca + thời điểm hết hạn phiên (đồng thời gia hạn TTL) */
        get: operations["get_study_info_api_v1_studies__study_id__get"];
        put?: never;
        post?: never;
        /** Xóa ngay phiên và mọi dữ liệu */
        delete: operations["delete_study_api_v1_studies__study_id__delete"];
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/studies/{study_id}/detect": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Quét gợi ý nốt (Detector 3D, CPU) trên toàn khối — trả Top-K ứng viên (z, y, x) để bác sĩ duyệt */
        post: operations["run_detect_api_v1_studies__study_id__detect_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/studies/{study_id}/export-package": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Tải gói kết quả .zip của cả ca (stream từ tệp tạm) */
        get: operations["export_package_api_v1_studies__study_id__export_package_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/studies/{study_id}/segmentations": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Danh sách phân đoạn trong phiên */
        get: operations["list_segs_api_v1_studies__study_id__segmentations_get"];
        put?: never;
        /** Segment AI từ một điểm click → mặt nạ 3D (origin: ai); `seed_source` truy vết nguồn điểm click */
        post: operations["create_ai_api_v1_studies__study_id__segmentations_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/studies/{study_id}/segmentations/import": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Nạp mặt nạ .nii / .nii.gz từ phần mềm ngoài (origin: manual, source: external_import) */
        post: operations["import_mask_api_v1_studies__study_id__segmentations_import_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/studies/{study_id}/segmentations/manual": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        get?: never;
        put?: never;
        /** Tạo phân đoạn vẽ tay (origin: manual, không gọi AI) */
        post: operations["create_manual_api_v1_studies__study_id__segmentations_manual_post"];
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/studies/{study_id}/segmentations/{sid}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Mặt nạ RLE + provenance + số đo (`layer=ai_raw`: bản AI gốc của mặt nạ ai_edited) */
        get: operations["get_seg_api_v1_studies__study_id__segmentations__sid__get"];
        put?: never;
        post?: never;
        /** Xóa một phân đoạn khỏi phiên */
        delete: operations["delete_seg_api_v1_studies__study_id__segmentations__sid__delete"];
        options?: never;
        head?: never;
        /** Lưu chỉnh sửa (thay / xóa lát) với khóa lạc quan `base_revision` (lệch → 409) */
        patch: operations["patch_seg_api_v1_studies__study_id__segmentations__sid__patch"];
        trace?: never;
    };
    "/api/v1/studies/{study_id}/segmentations/{sid}/export": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Tải kết quả lẻ của một phân đoạn (NIfTI / JSON / PNG) */
        get: operations["export_seg_api_v1_studies__study_id__segmentations__sid__export_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/studies/{study_id}/slices/{z}": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Ảnh lát PNG theo cửa sổ */
        get: operations["slice_png_api_v1_studies__study_id__slices__z__get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/api/v1/studies/{study_id}/slices/{z}/hu": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Mảng HU int16 của lát */
        get: operations["slice_hu_api_v1_studies__study_id__slices__z__hu_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/healthz": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Tiến trình còn sống */
        get: operations["healthz_healthz_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/metrics": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Chỉ số Prometheus */
        get: operations["metrics_metrics_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
    "/readyz": {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        /** Sẵn sàng: bundle mặc định đã nạp và tự kiểm 1 patch */
        get: operations["readyz_readyz_get"];
        put?: never;
        post?: never;
        delete?: never;
        options?: never;
        head?: never;
        patch?: never;
        trace?: never;
    };
}
export type webhooks = Record<string, never>;
export interface components {
    schemas: {
        /** AiVsEdited */
        AiVsEdited: {
            /** Dice 3D */
            dice_3d?: number | null;
            /** Volume Change Pct */
            volume_change_pct?: number | null;
        };
        /** AuditEntry */
        AuditEntry: {
            /** Action */
            action: string;
            /** Actor */
            actor: string;
            /** Detail */
            detail: string | null;
            /** Id */
            id: number;
            /** Ip */
            ip: string | null;
            /** Request Id */
            request_id: string | null;
            /**
             * Result
             * @description ok | denied | error
             */
            result: string;
            /** Status */
            status: number | null;
            /**
             * Study
             * @description 8 ký tự đầu của mã ca
             */
            study: string | null;
            /** Ts */
            ts: string;
        };
        /** AuditList */
        AuditList: {
            /** Entries */
            entries: components["schemas"]["AuditEntry"][];
        };
        /** Body_create_study_api_v1_studies_post */
        Body_create_study_api_v1_studies_post: {
            /**
             * Files
             * @description 1 tệp, hoặc 2 tệp .mhd + .raw
             */
            files: string[];
        };
        /** Body_import_mask_api_v1_studies__study_id__segmentations_import_post */
        Body_import_mask_api_v1_studies__study_id__segmentations_import_post: {
            /**
             * File
             * Format: binary
             * @description Mặt nạ NIfTI cùng hình học với ca đang mở
             */
            file: string;
            /** Note */
            note?: string | null;
        };
        /** Body_import_package_api_v1_studies_import_package_post */
        Body_import_package_api_v1_studies_import_package_post: {
            /**
             * File
             * Format: binary
             * @description Gói kết quả .zip
             */
            file: string;
        };
        /** Click */
        Click: {
            /** X */
            x: number;
            /** Y */
            y: number;
            /** Z */
            z: number;
        };
        /** DetectCandidateOut */
        DetectCandidateOut: {
            /**
             * Cid
             * @description Thứ hạng 1..K theo score giảm dần
             */
            cid: number;
            /**
             * Diameter Mm
             * @description Đường kính ước lượng = 2 × bán kính cầu dự đoán (mm)
             */
            diameter_mm: number;
            /** Score */
            score: number;
            /**
             * Zyx
             * @description Voxel nguyên (z, y, x) trên khối CT đang mở
             */
            zyx: number[];
        };
        /** DetectRequest */
        DetectRequest: {
            /**
             * Max Candidates
             * @description Số ứng viên tối đa (Top-K theo score)
             * @default 10
             */
            max_candidates: number;
            /**
             * Min Score
             * @description Ngưỡng score tối thiểu (mặc định default_score_thresh của bundle)
             */
            min_score?: number | null;
            /**
             * Model
             * @description Detector `id@version` trong registry_detect.yaml; mặc định bundle production
             */
            model?: string | null;
        };
        /** DetectResponse */
        DetectResponse: {
            /** Candidates */
            candidates: components["schemas"]["DetectCandidateOut"][];
            /** Detector Model */
            detector_model: string;
            /** Elapsed S */
            elapsed_s: number;
            /**
             * Flags
             * @description `lung_crop_fallback`, `out_of_domain:*` — cảnh báo, không chặn
             */
            flags: string[];
            /**
             * Min Score
             * @description Ngưỡng score đã áp dụng
             */
            min_score: number;
            /**
             * N Windows
             * @description Số cửa sổ 96³ đã chạy
             */
            n_windows: number;
            /**
             * Ran On
             * @description Nơi đã chạy lượt quét này: tại chỗ / máy GPU
             * @default local
             * @enum {string}
             */
            ran_on: "local" | "remote";
        };
        /** DetectorEntry */
        DetectorEntry: {
            /** Id */
            id: string;
            /** Is Default */
            is_default: boolean;
            /** Label */
            label: string;
            /** Loaded */
            loaded: boolean;
            /** Sha256 */
            sha256: string;
            /** Stage */
            stage: string;
            /**
             * Task
             * @default detect
             * @constant
             */
            task: "detect";
            /** Version */
            version: string;
        };
        /** ErrorDetail */
        ErrorDetail: {
            /** Code */
            code: string;
            /** Message */
            message: string;
        };
        /** ErrorResponse */
        ErrorResponse: {
            error: components["schemas"]["ErrorDetail"];
            /** Request Id */
            request_id?: string | null;
        };
        /** HTTPValidationError */
        HTTPValidationError: {
            /** Detail */
            detail?: components["schemas"]["ValidationError"][];
        };
        /** HealthResponse */
        HealthResponse: {
            /** Model */
            model?: string | null;
            /** Status */
            status: string;
        };
        /** InfoResponse */
        InfoResponse: {
            /** App Version */
            app_version: string;
            /** Caafseg Version */
            caafseg_version: string;
            /**
             * Compute
             * @description Nơi chạy mô hình: tại chỗ / máy GPU / máy GPU chưa sẵn sàng nên tạm chạy tại chỗ
             * @default local
             * @enum {string}
             */
            compute: "local" | "remote" | "remote_down";
            /**
             * Detector Available
             * @description Đã nạp Detector 3D production (Z9); False = chỉ phân đoạn bằng click
             * @default false
             */
            detector_available: boolean;
            /**
             * Detector Model
             * @description Detector đang phục vụ `id@version` (None nếu chưa nạp)
             */
            detector_model?: string | null;
            /** Disclaimer */
            disclaimer: string;
            limits: components["schemas"]["Limits"];
            /** Measure Version */
            measure_version: number;
            /**
             * Model
             * @description Bundle phục vụ mặc định `id@version` (None nếu chưa nạp)
             */
            model: string | null;
            /** Model Card */
            model_card?: {
                [key: string]: unknown;
            } | null;
            /** Model Ready */
            model_ready: boolean;
            /** Package Schema Version */
            package_schema_version: number;
        };
        /** Limits */
        Limits: {
            /** Max Inplane */
            max_inplane: number;
            /** Max Sessions */
            max_sessions: number;
            /** Max Slices */
            max_slices: number;
            /** Max Upload Mb */
            max_upload_mb: number;
            /**
             * Note Max Chars
             * @default 500
             */
            note_max_chars: number;
            /** Session Ttl Min */
            session_ttl_min: number;
        };
        /** LoginRequest */
        LoginRequest: {
            /**
             * Password
             * Format: password
             */
            password: string;
            /** Username */
            username: string;
        };
        /** ManualRequest */
        ManualRequest: {
            /**
             * Note
             * @description Ghi chú tự do — KHÔNG nhập tên, mã bệnh nhân, ngày sinh (Y14)
             */
            note?: string | null;
            /**
             * Slices
             * @description RLE theo lát; ≥ 1 lát không rỗng
             */
            slices: {
                [key: string]: number[];
            };
        };
        /** MeResponse */
        MeResponse: {
            /**
             * Auth Enabled
             * @description False = máy chủ chạy không cần đăng nhập
             */
            auth_enabled: boolean;
            user: components["schemas"]["UserOut"] | null;
        };
        /**
         * Measurements
         * @description Số đo hình học tái lập được từ mặt nạ (`caafseg.measure`, `measure_version: 1`) — không phải số đo đã kiểm định
         *     lâm sàng (Y16). `NaN` trả về `null`.
         */
        Measurements: {
            /** Diam 2D Max Mm */
            diam_2d_max_mm: number;
            /** Diam 3D Mm */
            diam_3d_mm: number;
            /** Hu Max */
            hu_max?: number | null;
            /** Hu Mean */
            hu_mean?: number | null;
            /** Hu Median */
            hu_median?: number | null;
            /** Hu Min */
            hu_min?: number | null;
            /** Hu Std */
            hu_std?: number | null;
            /** Long Axis Mm */
            long_axis_mm: number;
            /** Long Axis Z */
            long_axis_z?: number | null;
            /** Max Area Z */
            max_area_z?: number | null;
            /** Max Slice Mean Hu */
            max_slice_mean_hu?: number | null;
            /** Max Slice Min Hu */
            max_slice_min_hu?: number | null;
            /** Max Slice Std Hu */
            max_slice_std_hu?: number | null;
            /**
             * Mean Prob
             * @description Xác suất trung bình trong mặt nạ (chỉ mặt nạ AI)
             */
            mean_prob?: number | null;
            /** Measure Version */
            measure_version: number;
            /** N Components */
            n_components: number;
            /** N Slices */
            n_slices: number;
            /** N Voxels */
            n_voxels: number;
            /** Short Axis Mm */
            short_axis_mm: number;
            /** Solidity Max Slice */
            solidity_max_slice?: number | null;
            /** Touches Image Border */
            touches_image_border: boolean;
            /** Volume Mm3 */
            volume_mm3: number;
            /** Z Range */
            z_range?: number[] | null;
        } & {
            [key: string]: unknown;
        };
        /** ModelEntry */
        ModelEntry: {
            /** Id */
            id: string;
            /** Is Default */
            is_default: boolean;
            /** Label */
            label: string;
            /** Loaded */
            loaded: boolean;
            /** Sha256 */
            sha256: string;
            /** Stage */
            stage: string;
            /** Version */
            version: string;
        };
        /** ModelsResponse */
        ModelsResponse: {
            /** Bundles */
            bundles: components["schemas"]["ModelEntry"][];
            /** Default */
            default: string | null;
            /**
             * Default Detector
             * @description Detector production đang phục vụ (Z9)
             */
            default_detector?: string | null;
            /**
             * Detectors
             * @description Bundle Detector 3D trong registry_detect.yaml (tách riêng)
             */
            detectors?: components["schemas"]["DetectorEntry"][];
        };
        /** PasswordChangeRequest */
        PasswordChangeRequest: {
            /**
             * Current Password
             * Format: password
             */
            current_password: string;
            /**
             * New Password
             * Format: password
             */
            new_password: string;
        };
        /** PatchRequest */
        PatchRequest: {
            /**
             * Base Revision
             * @description `revision` mà bản chỉnh sửa dựa trên; lệch → 409
             */
            base_revision: number;
            /**
             * Note
             * @description Có trường này = đặt lại ghi chú (`null` = xóa); không có = giữ nguyên
             */
            note?: string | null;
            /**
             * Slices
             * @description Lát thay toàn bộ (RLE) hoặc xóa (`null`); chỉ các lát đã đổi
             */
            slices?: {
                [key: string]: number[] | null;
            };
        };
        /** ReloadDetectResponse */
        ReloadDetectResponse: {
            /** Detector Model */
            detector_model: string | null;
            /**
             * Error
             * @description Loại lỗi khi không tráo được (không kèm chi tiết)
             */
            error?: string | null;
            /** Previous Model */
            previous_model: string | null;
            /**
             * Swapped
             * @description True = đã tráo sang bundle production mới; False = giữ bundle cũ
             */
            swapped: boolean;
        };
        /** SegmentRequest */
        SegmentRequest: {
            click: components["schemas"]["Click"];
            /**
             * Detector Model
             * @description Detector `id@version` sinh gợi ý; chỉ dùng với auto_detect (bỏ trống = Detector đang phục vụ)
             */
            detector_model?: string | null;
            /**
             * Model
             * @description `id@version` trong registry; mặc định bundle production
             */
            model?: string | null;
            /**
             * Seed Source
             * @description Nguồn điểm click (Z11): `manual_click` (mặc định) hoặc `auto_detect` (bấm "Phân đoạn điểm này" trên một gợi ý)
             * @default manual_click
             * @enum {string}
             */
            seed_source: "manual_click" | "auto_detect";
            /**
             * Z Range
             * @description Dải lát [lo, hi] (gồm cả hai đầu) tự đặt
             */
            z_range?: [
                number,
                number
            ] | null;
        };
        /** SegmentationDetail */
        SegmentationDetail: {
            ai_vs_edited?: components["schemas"]["AiVsEdited"] | null;
            /** Click Zyx */
            click_zyx?: number[] | null;
            /** Created At */
            created_at: string;
            /**
             * Detector Model
             * @description Detector `id@version` sinh gợi ý (chỉ khi seed_source = auto_detect)
             */
            detector_model?: string | null;
            /** Edited At */
            edited_at?: string | null;
            /** Flags */
            flags: string[];
            /** Has Ai Raw */
            has_ai_raw: boolean;
            /**
             * Layer
             * @default mask
             * @enum {string}
             */
            layer: "mask" | "ai_raw";
            /** Measure Version */
            measure_version: number;
            measurements: components["schemas"]["Measurements"];
            /**
             * Model
             * @description `id@version` của bundle (None với manual)
             */
            model: string | null;
            /** N Patches */
            n_patches?: number | null;
            /** Note */
            note?: string | null;
            /**
             * Origin
             * @enum {string}
             */
            origin: "ai" | "ai_edited" | "manual";
            /**
             * Provenance Verified
             * @description False = nguồn gốc do gói / tệp ngoài tự khai báo, chưa xác thực (Y17)
             */
            provenance_verified: boolean;
            /** Revision */
            revision: number;
            /**
             * Seconds
             * @description Thời gian segment (chỉ với POST segment)
             */
            seconds?: number | null;
            /**
             * Seed Source
             * @description Nguồn điểm khởi tạo của mặt nạ AI (Z11): `manual_click` (bác sĩ tự chấm) | `auto_detect` (gợi ý Detector); None với manual
             */
            seed_source?: ("manual_click" | "auto_detect") | null;
            /** Shape Yx */
            shape_yx: number[];
            /** Sid */
            sid: string;
            /**
             * Slices
             * @description RLE theo lát {z: counts}, chỉ lát không rỗng
             */
            slices: {
                [key: string]: number[];
            };
            /**
             * Source
             * @enum {string}
             */
            source: "app" | "external_import";
            /** Z Range */
            z_range?: number[] | null;
        };
        /** SegmentationList */
        SegmentationList: {
            /** Segmentations */
            segmentations: components["schemas"]["SegmentationSummary"][];
            /** Study Id */
            study_id: string;
        };
        /** SegmentationSummary */
        SegmentationSummary: {
            ai_vs_edited?: components["schemas"]["AiVsEdited"] | null;
            /** Click Zyx */
            click_zyx?: number[] | null;
            /** Created At */
            created_at: string;
            /**
             * Detector Model
             * @description Detector `id@version` sinh gợi ý (chỉ khi seed_source = auto_detect)
             */
            detector_model?: string | null;
            /** Edited At */
            edited_at?: string | null;
            /** Flags */
            flags: string[];
            /** Has Ai Raw */
            has_ai_raw: boolean;
            /** Measure Version */
            measure_version: number;
            measurements: components["schemas"]["Measurements"];
            /**
             * Model
             * @description `id@version` của bundle (None với manual)
             */
            model: string | null;
            /** Note */
            note?: string | null;
            /**
             * Origin
             * @enum {string}
             */
            origin: "ai" | "ai_edited" | "manual";
            /**
             * Provenance Verified
             * @description False = nguồn gốc do gói / tệp ngoài tự khai báo, chưa xác thực (Y17)
             */
            provenance_verified: boolean;
            /** Revision */
            revision: number;
            /**
             * Seed Source
             * @description Nguồn điểm khởi tạo của mặt nạ AI (Z11): `manual_click` (bác sĩ tự chấm) | `auto_detect` (gợi ý Detector); None với manual
             */
            seed_source?: ("manual_click" | "auto_detect") | null;
            /** Sid */
            sid: string;
            /**
             * Source
             * @enum {string}
             */
            source: "app" | "external_import";
            /** Z Range */
            z_range?: number[] | null;
        };
        /** StudyCreated */
        StudyCreated: {
            /** Created At */
            created_at: string;
            /** Direction */
            direction: number[];
            /** Domain Warnings */
            domain_warnings?: string[];
            /**
             * Expires At
             * @description Hết hạn nếu không có request nào trước thời điểm này (TTL trượt, UTC)
             */
            expires_at: string;
            /**
             * Kind
             * @enum {string}
             */
            kind: "ct" | "package";
            /** Origin Xyz Mm */
            origin_xyz_mm: number[];
            /** Segmentations */
            segmentations?: components["schemas"]["SegmentationSummary"][];
            /** Session Ttl Min */
            session_ttl_min: number;
            /** Shape Zyx */
            shape_zyx: number[];
            /** Source Format */
            source_format?: string | null;
            /** Spacing Zyx Mm */
            spacing_zyx_mm: number[];
            /** Study Id */
            study_id: string;
            /**
             * Warnings
             * @description Cảnh báo khi nạp gói, ví dụ `measurement_mismatch:<sid>`
             */
            warnings?: string[];
        };
        /** StudyInfo */
        StudyInfo: {
            /** Created At */
            created_at: string;
            /** Direction */
            direction: number[];
            /** Domain Warnings */
            domain_warnings?: string[];
            /**
             * Expires At
             * @description Hết hạn nếu không có request nào trước thời điểm này (TTL trượt, UTC)
             */
            expires_at: string;
            /**
             * Kind
             * @enum {string}
             */
            kind: "ct" | "package";
            /** Origin Xyz Mm */
            origin_xyz_mm: number[];
            /** Session Ttl Min */
            session_ttl_min: number;
            /** Shape Zyx */
            shape_zyx: number[];
            /** Source Format */
            source_format?: string | null;
            /** Spacing Zyx Mm */
            spacing_zyx_mm: number[];
            /** Study Id */
            study_id: string;
        };
        /** UserCreateRequest */
        UserCreateRequest: {
            /**
             * Password
             * Format: password
             */
            password: string;
            /**
             * Role
             * @default doctor
             * @enum {string}
             */
            role: "doctor" | "admin";
            /** Username */
            username: string;
        };
        /** UserList */
        UserList: {
            /** Users */
            users: components["schemas"]["UserOut"][];
        };
        /** UserOut */
        UserOut: {
            /** Active */
            active: boolean;
            /** Created At */
            created_at: string;
            /** Last Login At */
            last_login_at: string | null;
            /**
             * Role
             * @enum {string}
             */
            role: "doctor" | "admin";
            /** Username */
            username: string;
        };
        /** UserPatchRequest */
        UserPatchRequest: {
            /** Active */
            active?: boolean | null;
            /** Password */
            password?: string | null;
        };
        /** ValidationError */
        ValidationError: {
            /** Context */
            ctx?: Record<string, never>;
            /** Input */
            input?: unknown;
            /** Location */
            loc: (string | number)[];
            /** Message */
            msg: string;
            /** Error Type */
            type: string;
        };
    };
    responses: never;
    parameters: never;
    requestBodies: never;
    headers: never;
    pathItems: never;
}
export type $defs = Record<string, never>;
export interface operations {
    audit_api_v1_admin_audit_get: {
        parameters: {
            query?: {
                limit?: number;
                before_id?: number | null;
                actor?: string | null;
                action?: string | null;
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["AuditList"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unauthorized */
            401: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Forbidden */
            403: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Conflict */
            409: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
            /** @description Too Many Requests */
            429: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
        };
    };
    audit_export_api_v1_admin_audit_export_get: {
        parameters: {
            query?: {
                format?: "csv";
            };
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "text/csv": unknown;
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unauthorized */
            401: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Forbidden */
            403: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Conflict */
            409: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
            /** @description Too Many Requests */
            429: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
        };
    };
    reload_detect_registry_api_v1_admin_reload_detect_registry_post: {
        parameters: {
            query?: never;
            header?: {
                /** @description Bearer <ADMIN_TOKEN> */
                authorization?: string | null;
            };
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ReloadDetectResponse"];
                };
            };
            /** @description Unauthorized */
            401: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Forbidden */
            403: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
        };
    };
    list_users_api_v1_admin_users_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["UserList"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unauthorized */
            401: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Forbidden */
            403: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Conflict */
            409: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Too Many Requests */
            429: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
        };
    };
    create_user_api_v1_admin_users_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["UserCreateRequest"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["UserOut"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unauthorized */
            401: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Forbidden */
            403: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Conflict */
            409: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
            /** @description Too Many Requests */
            429: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
        };
    };
    patch_user_api_v1_admin_users__username__patch: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                username: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["UserPatchRequest"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["UserOut"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unauthorized */
            401: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Forbidden */
            403: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Conflict */
            409: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
            /** @description Too Many Requests */
            429: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
        };
    };
    login_api_v1_auth_login_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["LoginRequest"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["MeResponse"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unauthorized */
            401: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Forbidden */
            403: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Conflict */
            409: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
            /** @description Too Many Requests */
            429: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
        };
    };
    logout_api_v1_auth_logout_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            204: {
                headers: {
                    [name: string]: unknown;
                };
                content?: never;
            };
        };
    };
    me_api_v1_auth_me_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["MeResponse"];
                };
            };
        };
    };
    change_password_api_v1_auth_password_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["PasswordChangeRequest"];
            };
        };
        responses: {
            /** @description Successful Response */
            204: {
                headers: {
                    [name: string]: unknown;
                };
                content?: never;
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unauthorized */
            401: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Forbidden */
            403: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Conflict */
            409: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
            /** @description Too Many Requests */
            429: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
        };
    };
    info_api_v1_info_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["InfoResponse"];
                };
            };
        };
    };
    models_api_v1_models_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ModelsResponse"];
                };
            };
        };
    };
    create_study_api_v1_studies_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "multipart/form-data": components["schemas"]["Body_create_study_api_v1_studies_post"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["StudyCreated"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Request Entity Too Large */
            413: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unsupported Media Type */
            415: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unprocessable Entity */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Service Unavailable */
            503: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
        };
    };
    import_package_api_v1_studies_import_package_post: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody: {
            content: {
                "multipart/form-data": components["schemas"]["Body_import_package_api_v1_studies_import_package_post"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["StudyCreated"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Request Entity Too Large */
            413: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unsupported Media Type */
            415: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unprocessable Entity */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Service Unavailable */
            503: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
        };
    };
    get_study_info_api_v1_studies__study_id__get: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                study_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["StudyInfo"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Request Entity Too Large */
            413: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unsupported Media Type */
            415: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unprocessable Entity */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Service Unavailable */
            503: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
        };
    };
    delete_study_api_v1_studies__study_id__delete: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                study_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            204: {
                headers: {
                    [name: string]: unknown;
                };
                content?: never;
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Request Entity Too Large */
            413: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unsupported Media Type */
            415: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unprocessable Entity */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Service Unavailable */
            503: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
        };
    };
    run_detect_api_v1_studies__study_id__detect_post: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                study_id: string;
            };
            cookie?: never;
        };
        requestBody?: {
            content: {
                "application/json": components["schemas"]["DetectRequest"] | null;
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["DetectResponse"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Validation Error */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HTTPValidationError"];
                };
            };
            /** @description Service Unavailable */
            503: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
        };
    };
    export_package_api_v1_studies__study_id__export_package_get: {
        parameters: {
            query?: {
                /** @description Lọc phân đoạn, ví dụ s001,s003 */
                sids?: string | null;
                include_ai_raw?: boolean;
            };
            header?: never;
            path: {
                study_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Gói kết quả CT + SEG (package_schema_version 1) */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/zip": unknown;
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Request Entity Too Large */
            413: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unsupported Media Type */
            415: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unprocessable Entity */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Service Unavailable */
            503: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
        };
    };
    list_segs_api_v1_studies__study_id__segmentations_get: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                study_id: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["SegmentationList"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Conflict */
            409: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Request Entity Too Large */
            413: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unsupported Media Type */
            415: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unprocessable Entity */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Service Unavailable */
            503: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
        };
    };
    create_ai_api_v1_studies__study_id__segmentations_post: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                study_id: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["SegmentRequest"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["SegmentationDetail"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Conflict */
            409: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Request Entity Too Large */
            413: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unsupported Media Type */
            415: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unprocessable Entity */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Service Unavailable */
            503: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
        };
    };
    import_mask_api_v1_studies__study_id__segmentations_import_post: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                study_id: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "multipart/form-data": components["schemas"]["Body_import_mask_api_v1_studies__study_id__segmentations_import_post"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["SegmentationDetail"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Conflict */
            409: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Request Entity Too Large */
            413: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unsupported Media Type */
            415: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unprocessable Entity */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Service Unavailable */
            503: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
        };
    };
    create_manual_api_v1_studies__study_id__segmentations_manual_post: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                study_id: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["ManualRequest"];
            };
        };
        responses: {
            /** @description Successful Response */
            201: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["SegmentationDetail"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Conflict */
            409: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Request Entity Too Large */
            413: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unsupported Media Type */
            415: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unprocessable Entity */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Service Unavailable */
            503: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
        };
    };
    get_seg_api_v1_studies__study_id__segmentations__sid__get: {
        parameters: {
            query?: {
                layer?: "mask" | "ai_raw";
            };
            header?: never;
            path: {
                study_id: string;
                sid: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["SegmentationDetail"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Conflict */
            409: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Request Entity Too Large */
            413: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unsupported Media Type */
            415: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unprocessable Entity */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Service Unavailable */
            503: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
        };
    };
    delete_seg_api_v1_studies__study_id__segmentations__sid__delete: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                study_id: string;
                sid: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            204: {
                headers: {
                    [name: string]: unknown;
                };
                content?: never;
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Conflict */
            409: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Request Entity Too Large */
            413: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unsupported Media Type */
            415: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unprocessable Entity */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Service Unavailable */
            503: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
        };
    };
    patch_seg_api_v1_studies__study_id__segmentations__sid__patch: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                study_id: string;
                sid: string;
            };
            cookie?: never;
        };
        requestBody: {
            content: {
                "application/json": components["schemas"]["PatchRequest"];
            };
        };
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["SegmentationDetail"];
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Conflict */
            409: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Request Entity Too Large */
            413: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unsupported Media Type */
            415: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unprocessable Entity */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Service Unavailable */
            503: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
        };
    };
    export_seg_api_v1_studies__study_id__segmentations__sid__export_get: {
        parameters: {
            query?: {
                format?: "nifti" | "json" | "png";
            };
            header?: never;
            path: {
                study_id: string;
                sid: string;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/gzip": unknown;
                    "application/json": unknown;
                    "image/png": unknown;
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Conflict */
            409: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Request Entity Too Large */
            413: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unsupported Media Type */
            415: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unprocessable Entity */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Service Unavailable */
            503: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
        };
    };
    slice_png_api_v1_studies__study_id__slices__z__get: {
        parameters: {
            query?: {
                window?: "lung" | "mediastinum" | "custom";
                /** @description Mức cửa sổ (HU) khi window=custom */
                wl?: number | null;
                /** @description Độ rộng cửa sổ (HU) khi window=custom */
                ww?: number | null;
            };
            header?: never;
            path: {
                study_id: string;
                z: number;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description PNG xám 8 bit, 1 pixel = 1 voxel (không nội suy) */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "image/png": unknown;
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Request Entity Too Large */
            413: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unsupported Media Type */
            415: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unprocessable Entity */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Service Unavailable */
            503: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
        };
    };
    slice_hu_api_v1_studies__study_id__slices__z__hu_get: {
        parameters: {
            query?: never;
            header?: never;
            path: {
                study_id: string;
                z: number;
            };
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Mảng HU int16 little-endian hàng-ưu-tiên (Y, X); kích thước ở header X-Slice-Shape */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/octet-stream": unknown;
                };
            };
            /** @description Bad Request */
            400: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Not Found */
            404: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Request Entity Too Large */
            413: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unsupported Media Type */
            415: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Unprocessable Entity */
            422: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
            /** @description Service Unavailable */
            503: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["ErrorResponse"];
                };
            };
        };
    };
    healthz_healthz_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HealthResponse"];
                };
            };
        };
    };
    metrics_metrics_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content?: never;
            };
        };
    };
    readyz_readyz_get: {
        parameters: {
            query?: never;
            header?: never;
            path?: never;
            cookie?: never;
        };
        requestBody?: never;
        responses: {
            /** @description Successful Response */
            200: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HealthResponse"];
                };
            };
            /** @description Service Unavailable */
            503: {
                headers: {
                    [name: string]: unknown;
                };
                content: {
                    "application/json": components["schemas"]["HealthResponse"];
                };
            };
        };
    };
}
